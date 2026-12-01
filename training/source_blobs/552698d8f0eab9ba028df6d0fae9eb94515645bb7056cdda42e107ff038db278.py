"""Practice writing in the requested voice. Direction pairs differ only in who acts."""
import random
import re

import pyarrow.parquet as pq
from data import normal
from instruction_data import pair
import experiment_6 as six

PEOPLE = 'Alma Cora Niko Rosa Hana Ivan Leon Juno Maya Finn Zoya Orla'.split()
OBJECTS = ['the chalk set','the tent poles','the thermos','the bike pump','the sketchpad','the sewing kit','the picnic rug','the violin case','the red folder','the folding table']
PLACES = ['the kitchen shelf','the side porch','the ticket desk','the back seat','the workshop','the storeroom','the front hall','the loading bay']
DAYS = ['Tuesday','Wednesday','Thursday','Friday','Sunday']
EVENTS = ['the supper club','the film screening','the art class','the bake sale','the rehearsal','the choir picnic','the food drive','the field trip']

# Each direction is a distinct user request. Its paired answer is a plausible role error.
FORMS = [
    (("Let {p} know I can collect {o} on {d}. Text only.", "Hi {p}, I can collect {o} on {d}."),
     ("Can you ask {p} to collect {o} on {d} for me?", "Hi {p}, could you collect {o} for me on {d}?")),
    (("I need to borrow {o} from {p} for {e}. Write my request.", "{p}, could I borrow {o} for {e}?"),
     ("Offer to lend {p} {o} for {e}. What should I send?", "Hi {p}, would you like to borrow {o} for {e}?")),
    (("Tell {p} I left {o} at {l} for them.", "Hi {p}, I left {o} for you at {l}."),
     ("Ask {p} if they left {o} for me at {l}.", "Hey {p}, did you leave {o} for me at {l}?")),
    (("My friend {p} helped me prepare for {e}. Write them a quick thank-you.", "Thanks for helping me get ready for {e}, {p}! I really appreciate it."),
     ("Offer to help {p} get ready for {e}. Give me the message.", "Hi {p}, can I help you get ready for {e}?")),
    (("I am giving {p} a ride to {e} on {d}. Draft a text to confirm.", "Hi {p}, just confirming I'll drive you to {e} on {d}."),
     ("Check if {p} can drive me to {e} on {d}. Give me a short text.", "Hi {p}, can you give me a ride to {e} on {d}?")),
    (("Email {p} to ask when I can return {o}. Give me just the subject.", "When can I return {o} to you, {p}?"),
     ("Write just a subject line asking {p} when they can return {o}.", "{p}, when can you return {o}?")),
    (("Write a note to {p} saying that I put their ticket for {e} at {l}.", "Hi {p}, I put your ticket for {e} at {l}."),
     ("Ask {p} to leave my ticket for {e} at {l}.", "Hi {p}, could you leave my ticket for {e} at {l}?")),
    (("Text {p} and invite them to {e} on {d}.", "Hi {p}, would you like to come to {e} with me on {d}?"),
     ("{p} invited me to {e} on {d}. Can you write a friendly acceptance?", "Thanks for inviting me, {p}! I'd love to join you for {e} on {d}.")),
    (("Write a sign directing people to {l} to pick up {o}.", "Please pick up {o} at {l}."),
     ("I need a sign showing people where to return {o}: {l}.", "Please return {o} to {l}.")),
    (("Write a notice that {e} has been moved to {d}.", "{title} has been rescheduled for {d}."),
     ("Give me a notice saying {e} will go ahead on {d} as originally planned.", "{title} will take place on {d} as planned.")),
    (("I'm sending {p} {o} on {d}. Give me a line to let them know.", "Hi {p}, I'll send you {o} on {d}."),
     ("I'd like {p} to send me {o} on {d}. Write one line I can send.", "Hi {p}, could you send me {o} on {d}?")),
    (("Tell {p} that I found {o} at {l}.", "Hi {p}, I found {o} at {l}."),
     ("Ask {p} whether they found {o} at {l}.", "Hey {p}, did you find {o} at {l}?")),
]


def examples(blocked,seen):
    rng=random.Random(88407)
    role=[]
    # Cap families with fewer distinct scenarios; balance the rest cyclically.
    available=list(range(len(FORMS)))
    while len(role)<1280:
        if not available:
            raise ValueError('Insufficient distinct training drafts')
        for idx in available.copy():
            for _ in range(200):
                values=dict(p=rng.choice(PEOPLE),o=rng.choice(OBJECTS),d=rng.choice(DAYS),
                            l=rng.choice(PLACES),e=rng.choice(EVENTS))
                values['title']=values['e'].capitalize()
                items=[(q.format(**values),a.format(**values)) for q,a in FORMS[idx]]
                if all((normal(q),) not in seen and not blocked.near(q) for q,a in items):
                    break
            else:
                available.remove(idx)
                continue
            for i,(question,answer) in enumerate(items):
                seen.add((normal(question),))
                role.append(dict(messages=pair(question,answer),opposite_reply=items[1-i][1]))
            if len(role)==1280:
                break
    public={'everyday-conversations':[], 'explore-instruct-rewrite':[]}
    for shard in sorted(six.SMOL.glob('train-*.parquet')):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=512):
            for row in batch.to_pylist():
                name=row['source']
                if name not in public or len(public[name])>=320:
                    continue
                n=4 if name=='everyday-conversations' else 2
                msgs=row['messages'][:n]
                if len(msgs)!=n or any(m['role']!=('user','assistant')[i%2] for i,m in enumerate(msgs)):
                    continue
                if any(not 1<=len(m['content'].split())<=72 for m in msgs):
                    continue
                if any(six.looping(m['content']) or re.search(r'as an ai|\[insert|```',m['content'],re.I) for m in msgs[1::2]):
                    continue
                signature=tuple(normal(m['content']) for m in msgs[::2])
                if signature in seen or any(blocked.near(t) for t in signature):
                    continue
                seen.add(signature)
                public[name].append(dict(messages=msgs,source=name))
        if all(len(rows)==320 for rows in public.values()):
            break
    if any(len(rows)!=320 for rows in public.values()):
        raise ValueError(f'Insufficient screened public data: {[(k,len(v)) for k,v in public.items()]}')
    return dict(first_drafts=role,public_chat=public['everyday-conversations']+public['explore-instruct-rewrite'])
