"""Build paired message revisions. Each history has two different valid continuations."""
import random
from string import Formatter

from data import normal
from instruction_data import pair

VALUES = {
    'person': 'Rory|Tariq|Mei|Jude|Greta|Anika|Noah|Esme|Cal|Ren|Toby|Imani'.split('|'),
    'day': 'Monday|Wednesday|Thursday|Saturday|Sunday'.split('|'),
    'time': 'half past two|eleven|four thirty|noon|nine fifteen|five'.split('|'),
    'place': 'the pavilion|the visitor center|the clock tower|the greenhouse|the front office|the boat shed'.split('|'),
    'event': 'the craft fair|the repair workshop|the book sale|the neighborhood cleanup|the open rehearsal|the plant exchange'.split('|'),
    'object': 'sketchbooks|folding chairs|safety pins|aprons|markers|paper lanterns|paintbrushes'.split('|'),
    'count': 'two|three|four|five|six|eight'.split('|'),
    'color': 'orange|purple|white|green|black|blue'.split('|'),
    'food': 'plums|cherries|pears|walnuts|peaches|hazelnuts|mangoes|dates|cranberries|raisins|almonds|nectarines'.split('|'),
    'month': 'January|April|August|September|December'.split('|'),
}

# Each answer expresses every slot in the request. The full text is rendered again after an edit.
FORMS = [
    ("Text {person} about meeting at {place} on {day}.",
     "Hi {person}, can we meet at {place} on {day}?"),
    ("Write an invitation for {person} to {event} on {day}.",
     "Hey {person}, would you like to come to {event} on {day}?"),
    ("I need a reminder to take {count} {object} to {place}.",
     "Remember to take {count} {object} to {place}."),
    ("What should the flyer say if {event} starts at {time} on {day}?",
     "Join us for {event} on {day} at {time}!"),
    ("Tell {person} where the {color} {object} are: they're at {place}.",
     "{person}, you'll find the {color} {object} at {place}."),
    ("Draft an announcement that {event} is moving to {place} on {day}.",
     "On {day}, {event} will take place at {place}. See you there!"),
    ("I want to thank {person} for bringing {object} to {event}. What can I say?",
     "Thanks for bringing the {object} to {event}, {person}. I really appreciate your help!"),
    ("Label these dried {food} with the packing month, {month}.",
     "Dried {food} — packed in {month}"),
    ("Compose a subject line about picking up {object} on {day} at {place}.",
     "Picking up {object} on {day} at {place}"),
    ("Ask {person} to set aside {count} {color} {object} for me.",
     "Hi {person}, could you set aside {count} {color} {object} for me? Thanks!"),
    ("Give me ready-to-send wording to let {person} know I'll be at {place} by {time}.",
     "Hi {person}, I'll be at {place} by {time}."),
    ("Make a counter sign saying there are fresh {food} for sale on {day}.",
     "Fresh {food} for sale on {day}!"),
    ("Write a calendar entry for {event} at {place} at {time}.",
     "{event} at {place}, {time}"),
    ("Ask {person} if we can pick up {object} on {day}.",
     "{person}, could we pick up the {object} on {day}?"),
    ("Leave a note telling the crew to bring the {color} {object} to {event}.",
     "Please bring the {color} {object} to {event}. Thank you!"),
    ("Give me a packing list in one line: {count} {object} and a bag of {food}.",
     "Pack {count} {object} and a bag of {food}."),
]
EDITS = [
    "One change: use {new} instead of {old}. Give me the finished wording.",
    "Actually, {new}, not {old}. Can you update that?",
    "Replace {old} with {new} and send the whole thing again.",
    "Everything else is right. Change {old} to {new}.",
    "Could you redo that with {new} instead?",
    "Correction: it should say {new}. What's the new version?",
    "Keep the rest and make it {new}.",
    "I meant {new} instead of {old}. Just give me the revised wording.",
]


def demonstrations(blocked, seen):
    rng = random.Random(97146)
    rows = []
    first_turns = set()
    for i in range(640):
        request, reply = FORMS[i % len(FORMS)]
        slots = [field for _, field, _, _ in Formatter().parse(request) if field]
        for _ in range(5000):
            values = {slot: rng.choice(VALUES[slot]) for slot in slots}
            initial = request.format(**values)
            if normal(initial) in first_turns or blocked.near(initial):
                continue
            first = reply.format(**values)
            alternatives = []
            for slot in rng.sample(slots, 2):
                old = values[slot]
                new = rng.choice([v for v in VALUES[slot] if v != old])
                correction = rng.choice(EDITS).format(old=old, new=new)
                signature = (normal(initial), normal(correction))
                if signature in seen or blocked.near(correction):
                    break
                revised = reply.format(**{**values, slot: new})
                if revised != first.replace(old,new) or old in revised or new not in revised:
                    raise ValueError('Revision changes more than the requested fact')
                alternatives.append((signature, pair(initial,first)+pair(correction,revised)))
            if len(alternatives) == 2:
                first_turns.add(normal(initial))
                for signature, messages in alternatives:
                    seen.add(signature)
                    rows.append(dict(messages=messages,source='authored-paired-revision'))
                break
        else:
            raise ValueError(f'Insufficient distinct revision pairs for {request}')
    return {'paired_revisions':rows}
