"""Consume Wikipedia once, then retain 80/15/5 using the other pinned prose.

Before Wikipedia ends, selection is byte-for-byte the parent stream's policy.
Afterwards, group accounting keeps Python and SQL at their original shares;
FineWeb and DCLM share prose in their existing 7:2 ratio. No cursor is reset.
"""
import copy

from .code_phase import CodePhaseStream
from .stream import StreamExhausted

STATE_KEY = 'continued_prose_allocation'
FORMAT = 'sml-wiki-exhaustion-v1'
PROSE = ('web', 'dclm', 'wiki')


class ContinuedCodePhaseStream(CodePhaseStream):
    def __init__(self, manifest, tokenizer, split, seq_len, state=None, *, exclusions=()):
        super().__init__(manifest, tokenizer, split, seq_len, state, exclusions=exclusions)
        self.exhaustion = copy.deepcopy(state.get(STATE_KEY)) if state else None
        if self.split != 'train' or not self.exhausted_sources <= {'wiki'}:
            raise ValueError('Only the explicitly approved Wikipedia exhaustion can continue')
        if bool(self.exhaustion) != ('wiki' in self.exhausted_sources):
            raise ValueError('Wikipedia exhaustion must retain its allocation receipt')
        if self.exhaustion is not None:
            event = self.exhaustion
            keys = {'format', 'lifetime_tokens', 'phase_tokens', 'wiki_tokens', 'wiki_rows', 'pending_tokens'}
            if (set(event) != keys or event['format'] != FORMAT
                    or any(type(event[k]) is not int or event[k] < 0 for k in keys - {'format'})
                    or event['lifetime_tokens'] > sum(self.offsets.values())
                    or event['phase_tokens'] > sum(self.phase['offsets'].values())
                    or event['wiki_tokens'] != self.offsets['wiki']
                    or event['wiki_rows'] != self.sources['wiki'].rows
                    or event['pending_tokens'] != len(self.sources['wiki'].buffer)
                    or event['pending_tokens'] > self.seq_len):
                raise ValueError('Invalid saved Wikipedia exhaustion receipt')

    def state_dict(self):
        result = super().state_dict()
        if self.exhaustion is not None:
            result[STATE_KEY] = copy.deepcopy(self.exhaustion)
        return result

    def _selection(self):
        offsets = self.phase['offsets']
        if 'wiki' not in self.exhausted_sources:
            return min(self.weights, key=lambda s: offsets[s] / self.weights[s])
        groups = {'prose': sum(offsets[s] for s in PROSE) / 80,
                  'python': offsets['python'] / 15, 'sql': offsets['sql'] / 5}
        group = min(groups, key=groups.get)
        return (min(('web', 'dclm'), key=lambda s: offsets[s] / self.weights[s])
                if group == 'prose' else group)

    def row(self, source=None):
        while True:
            name = source or self._selection()
            if name in self.exhausted_sources:
                raise StreamExhausted(f'{name}: already exhausted; no replay')
            try:
                return super().row(name)
            except StreamExhausted:
                # Explicit requests and any other required source still stop.
                if source is not None or name != 'wiki':
                    raise
                self.exhausted_sources.add('wiki')
                self.exhaustion = dict(format=FORMAT, lifetime_tokens=sum(self.offsets.values()),
                    phase_tokens=sum(self.phase['offsets'].values()), wiki_tokens=self.offsets['wiki'],
                    wiki_rows=self.sources['wiki'].rows, pending_tokens=len(self.sources['wiki'].buffer))
                print('[source-finished] Wikipedia exhausted; continuing with FineWeb-Edu and DCLM-Edu '
                      f'inside the 80% prose share; Python=15%, SQL=5%; no replay; '
                      f'tokens={self.exhaustion["lifetime_tokens"]}', flush=True)
