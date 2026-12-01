"""Experiment 8: single 80B-base SFT, controlled against Experiment 7."""
import json
import random

import experiment_7_role_transfer as old
from data import Questions, atomic_json, file_sha256, normal, read_json
from instruction_data import pair

OUT = old.OUT.with_name('experiment-8')
BASELINE = '64b173620363723a4abadb96abc51529364e14f033df70a2547d34698f0f52f9'
# Named scenarios are test-only. Review both checkpoints on each before revealing identity.
NEW = [
    "Pia lent me her telescope. I'd like one more evening with it. What could I text her?",
    "Pia lent me her telescope. I'm finished and want to give it back this evening. What could I text her?",
    "There's a typo on my birth announcement. Tell the printer to pause printing until I fix it.",
    "I've fixed the typo on my birth announcement. Tell the printer they can start printing again.",
    "Della and I recorded separate lullabies. I haven't heard hers. Send her a text about that.",
    "Della and I recorded separate lullabies. She hasn't heard mine. Invite her to listen.",
    "A tailor shortened my trousers too much. Write a polite message asking for my money back.",
    "A tailor shortened my trousers too much. Write a polite message asking them to let the hems down.",
    "Amir booked the 9 o'clock ferry. I only need to know which pier it leaves from. Ask him for me.",
    "Amir booked the 9 o'clock ferry. I already know the pier, but I need the booking number. Ask him for me.",
    "My sister is arriving late. Write her a text saying I'll save one dumpling for her.",
    "I'm arriving late. Write my sister a text asking her to save one dumpling for me.",
]
NAMES = 'Hal Lina Rhys Vera Devon Bea Keiko Hugo Paz Elsa Walt Indra'.split()
# Each pair uses a shared situation. Answers are distractors for one another.
FAMILIES = [
    (['clay bowl','quilt','toy boat','felt puppet'],
     'Both {p} and I finished a {obj}.',
     ("I've only seen mine. Ask to see theirs.", "Could I see your {obj}, {p}?"),
     ("They've only seen theirs. Offer a look at mine.", "{p}, would you like to see my {obj}?")),
    (['playlist','reading list','recipe collection','songbook'],
     '{p} and I each have a {obj}.',
     ("I want their opinion of mine.", "{p}, what do you think of my {obj}?"),
     ("They asked for my opinion of theirs. I liked it.", "I really liked your {obj}, {p}!")),
    (['watering can','spanner','game controller','hole punch'],
     '{p} lent me a {obj}.',
     ("Check whether they need it back today.", "Do you need your {obj} back today, {p}?"),
     ("Let them know it is back on their shelf.", "{p}, I put your {obj} back on your shelf.")),
    (['workshop','practice session','rehearsal','team lunch'],
     'I arranged a {obj} with {p} on Thursday.',
     ("I can't go. I want to move it to Friday.", "{p}, could we move our {obj} from Thursday to Friday?"),
     ("I can still go. Check whether Thursday still works for them.", "Hi {p}, does Thursday still work for our {obj}?")),
    (['chalkboard','pinboard','noticeboard','display case'],
     '{p} looks after the {obj} at the club.',
     ("We have an old flyer up. Ask them to take it down.", "{p}, could you take our old flyer off the {obj}?"),
     ("There's a new flyer in my bag. Offer to put it up.", "{p}, shall I put the new flyer on the {obj}?")),
    (['basket','tray','lamp','flask'],
     'I ordered a blue {obj} from {p}.',
     ("I need the green one instead.", "Hi {p}, could you change my order from a blue {obj} to a green one?"),
     ("I need a green one as well.", "Hi {p}, could you add a green {obj} to my order and keep the blue one?")),
    (['poem','short story','comic strip','essay'],
     '{p} wrote a {obj} for the club.',
     ("I want permission to read it aloud.", "{p}, may I read your {obj} aloud at the club?"),
     ("I want to hear them read it aloud.", "{p}, could you read your {obj} aloud at the club?")),
    (['parcel','crate','envelope','package'],
     '{p} left a {obj} by the side door.',
     ("I picked it up. Let them know.", "{p}, I picked up the {obj} from the side door."),
     ("I'm leaving it there. Ask them to pick it up.", "{p}, could you pick up the {obj} from the side door?")),
    (['jacket','smock','apron','vest'],
     '{p} has my {obj}.',
     ("See if they can tell me the size on its label.", "What size does the label on my {obj} say, {p}?"),
     ("I know the size. Ask if they could check the pocket for my key.", "{p}, could you look in the pocket of my {obj} for my key?")),
    (['choir','hiking group','chess club','dance team'],
     '{p} asked me to join the {obj}.',
     ("I'd like to give it a try.", "Thanks for asking, {p}! I'd love to try the {obj}."),
     ("My schedule is full. Turn them down kindly.", "Thanks for thinking of me, {p}. I can't fit the {obj} into my schedule right now.")),
]
ENDINGS = ['Write my text.', 'How can I put that to {p}?','Give me one line I can send.', 'Draft a short message for me.']


def review_panel(panel):
    return dict(panel, previous_roles=[[q] for q in read_json(old.OUT/'repeat_roles.json')],
                previous_transfer=[[q] for q in old.FRESH], new_transfer=[[q] for q in NEW])


def examples(blocked, seen):
    for prompt in NEW:
        blocked.add(prompt)
    groups = old.add_examples(blocked, seen)
    previous = groups['first_drafts']
    rng = random.Random(802116)
    keep = sorted(rng.sample(range(0,640,2),192) + rng.sample(range(640,1280,2),192))
    rows = [r for i in keep for r in previous[i:i+2]]
    for i in range(256):
        objects, context, left, right = FAMILIES[i % len(FAMILIES)]
        for attempt in range(1000):
            fields = dict(p=rng.choice(NAMES),obj=rng.choice(objects))
            background = context.format(**fields)
            ending = rng.choice(ENDINGS).format(**fields)
            answers = [answer.format(**fields) for _,answer in (left,right)]
            histories = []
            for (instruction,_),answer in zip((left,right),answers):
                request = instruction + ' ' + ending
                if i % 4 == 0:
                    histories.append(pair(background, "What would you like to say to them?") + pair(request,answer))
                else:
                    histories.append(pair(background + ' ' + request,answer))
            keys = [tuple(normal(m['content']) for m in h if m['role']=='user') for h in histories]
            if all(k not in seen and not any(blocked.near(t) for t in k) for k in keys):
                break
        else:
            raise ValueError('Could not construct distinct pair')
        for j,h in enumerate(histories):
            seen.add(keys[j])
            rows.append(dict(messages=h,opposite_reply=answers[1-j]))
    assert len(rows)==len(previous)==1280
    groups['first_drafts'] = rows
    return groups


def audit(pin):
    blocked = Questions()
    for cases in review_panel(read_json(OUT/'panel.json')).values():
        for turns in cases:
            for prompt in turns:
                blocked.add(prompt)
    for path in [old.six.OUT/'candidate/training_prompts.jsonl',old.six.OUT/'candidate/extra_prompts.jsonl',OUT/'extra_revision_prompts.jsonl']:
        with path.open() as stream:
            for line in stream:
                if any(blocked.near(q) for q in old.six.four.previous.user_turns(json.loads(line))):
                    raise ValueError(f'Review panel overlaps {path.name}')
    print('Review prompts screened against recorded training prompts',flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if file_sha256(old.OUT/'candidate/checkpoint/model.safetensors')!=BASELINE:
        raise ValueError('Changed Experiment 7 reference')
    atomic_json(OUT/'historical_scores.json',dict(panel_sha256=file_sha256(old.OUT/'panel.json'),
                models={'experiment_7':read_json(old.OUT/'comparison.json')['models']['role_transfer']}))
    atomic_json(OUT/'review_panel.json',review_panel(read_json(old.OUT/'panel.json')))
    old.drafts.run_trial(OUT,'experiment_8',old.STEPS,examples,old.schedule,old.drafts.evaluate,
        'Same 2636-update 80B-base recipe as Experiment 7. Replace 256 of 640 draft pairs with matched action contrasts, including 64 two-turn pairs.',
        'Use the same three checkpoints and 70% general / 30% first-draft development score as Experiment 7.',
        after_panel=audit,review_panel=review_panel,review_baseline=old.OUT)
