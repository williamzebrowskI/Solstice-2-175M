"""Single SFT from 80B. Teach the speaker's role with matched scenarios and two-turn drafts."""
import random
import re

import experiment_7_drafts as drafts
from data import Questions, Tokenizer, atomic_json, normal, read_json
from instruction_data import pair

seven = drafts.seven
six = seven.six
OUT = six.OUT.with_name('experiment-7-role-transfer')
STEPS = (2260, 2450, 2636)

# A new test panel, frozen before training. Each adjacent pair reverses who acts.
FRESH = [
    "Mira's exhibition needs a sign-language interpreter. I know how to sign. Write Mira a text offering my help.",
    "My exhibition needs a sign-language interpreter. Mira knows how to sign. Write Mira a text asking for her help.",
    "Ravi's lunch break is too short to queue at the bakery. I have time. Give me a line offering to stand in line for him.",
    "My lunch break is too short to queue at the bakery. Ravi has time. Give me a line asking him to stand in line for me.",
    "Nell and I each drew a map. She's seen mine. I'd love to see hers. What should I text her?",
    "Nell and I each drew a map. I've seen hers. I'd love to show her mine. What should I text her?",
    "Otis is my cohost. He lost his voice and I can introduce tonight's speaker. Write my message to Otis.",
    "Otis is my cohost. I lost my voice and need him to introduce tonight's speaker. Write my message to Otis.",
]
ACTIONS = [
    "sort the seed packets", "proofread the menu", "repair the kite", "label the moving boxes",
    "count the raffle slips", "fold the napkins", "set out the chairs", "paint the gate",
    "sort the postcards", "mend the curtain", "check the bicycle tires", "pack the jars",
    "measure the doorway", "sharpen the pencils", "clean the fish tank", "bind the booklets",
    "hang the lanterns", "bring in the plants", "weigh the parcels", "hang the banner",
]
NAMES = "Sana Vic Lola Heath Ari Jules Miles Inez Enid Tomas Freya Noel".split()
WHEN = ["before lunch", "tomorrow", "this afternoon", "before we leave", "on Monday", "this weekend"]
FRAMES = [
    ("I have time to {a} {t}. Find out if {p} would like a hand. Just my message.",
     "{p} has time to {a} {t}. Find out if they'd give me a hand. Just my message."),
    ("It's {p}'s job to {a} {t}, but I could take it on. Write what I'd say.",
     "It's my job to {a} {t}, but {p} could take it on. Write what I'd say."),
    ("{p} needs someone to {a} {t}. I can do it. What should I text?",
     "I need someone to {a} {t}. See whether {p} can do it. What should I text?"),
    ("My job is done; {p} still has to {a} {t}. I'd like to do it for them. Draft one line.",
     "{p}'s job is done; I still have to {a} {t}. I'd like them to do it for me. Draft one line."),
    ("Write to {p}. The favor I'm offering is to {a} {t}.",
     "Write to {p}. The favor I'm asking of them is to {a} {t}."),
    ("Who needs a hand? {p}. Who is free? Me. Task: {a} {t}. Write my message to them.",
     "Who needs a hand? Me. Who is free? {p}. Task: {a} {t}. Write my message to them."),
]
ANSWERS = [
    ("Hey {p}, would you like me to {a} {t}?", "Hey {p}, could you {a} for me {t}?"),
    ("I can {a} for you {t}, {p}. Would that help?", "{p}, would you be able to {a} for me {t}?"),
    ("{p}, happy to {a} {t} if you'd like a hand.", "{p}, could you help me {a} {t}?"),
    ("Hi {p}, I can {a} {t} if you need someone.", "Hi {p}, can I ask you to {a} {t}?"),
]


def add_examples(blocked, seen):
    repeat = read_json(OUT/'repeat_roles.json')
    for question in [*repeat, *FRESH]:
        blocked.add(question)
    groups = drafts.add_examples(blocked, seen)
    rng = random.Random(71234)
    old = groups['first_drafts']
    keep = rng.sample(range(0, len(old), 2), 320)
    rows = [row for i in keep for row in old[i:i+2]]
    i = 0
    while i < 320:
        values = dict(p=rng.choice(NAMES), a=rng.choice(ACTIONS), t=rng.choice(WHEN))
        prompts = [q.format(**values) for q in FRAMES[i % len(FRAMES)]]
        replies = [a.format(**values) for a in rng.choice(ANSWERS)]
        histories = []
        for direction, (q, answer) in enumerate(zip(prompts, replies)):
            if i % 4 == 0:
                actor = "I can." if direction == 0 else f"{values['p']} can."
                initial = f"I need a message about who can {values['a']} {values['t']}. It's for {values['p']}."
                history = pair(initial, "Who can take care of it?") + pair(actor + " Write the text for me.", answer)
            else:
                history = pair(q, answer)
            histories.append(history)
        signatures = [tuple(normal(m['content']) for m in h if m['role']=='user') for h in histories]
        if any(sig in seen or any(blocked.near(turn) for turn in sig) for sig in signatures):
            continue
        for j, history in enumerate(histories):
            seen.add(signatures[j])
            rows.append(dict(messages=history, opposite_reply=replies[1-j]))
        i += 1
    groups['first_drafts'] = rows
    return groups


def schedule(data, tok):
    original = drafts.make_schedule(data, tok)
    rng = random.Random(43710)
    formats = six.formatting.schedule({'chat':data['format_replay'],'seed':six.formatting.SEED},tok)
    replay = rng.sample(formats,32) + rng.sample([b for b in original if b[0]=='choices'],32)
    rng.shuffle(replay)
    start = 1200
    span = len(original)-start
    result = original[:start]
    for i, batch in enumerate(original[start:]):
        result.append(batch)
        result.extend(replay[i*len(replay)//span:(i+1)*len(replay)//span])
    assert len(result) == STEPS[-1]
    return result


def check_roles(pin):
    # Check the added evaluation items against recorded old and new training prompts as well.
    import json
    test = Questions()
    repeat = read_json(OUT/'repeat_roles.json')
    for prompt in repeat + FRESH:
        test.add(prompt)
    for path in [six.OUT/'candidate/training_prompts.jsonl',six.OUT/'candidate/extra_prompts.jsonl',OUT/'extra_revision_prompts.jsonl']:
        with path.open() as stream:
            for line in stream:
                if any(test.near(q) for q in six.four.previous.user_turns(json.loads(line))):
                    raise ValueError(f'Role test overlap in {path.name}')
    model = seven.TransformerLM(seven.TransformerConfig(**read_json(pin/'model.safetensors.json')['recipe']['model']))
    model.load_weights(str(pin/'model.safetensors'),strict=True)
    model.eval()
    tok = Tokenizer(pin/'tokenizer')
    for group,prompts in [('repeat',repeat),('fresh',FRESH)]:
        atomic_json(OUT/f'{group}_role_replies.json',[
            dict(prompt=q,reply=six.rollout(model,tok,[q])[-1]) for q in prompts
        ])


if __name__ == '__main__':
    atomic_json(OUT/'fresh_roles.json',FRESH)
    drafts.run_trial(OUT,'role_transfer',STEPS,add_examples,schedule,drafts.evaluate,
        'Retain 320 first-draft training pairs. Add 320 matched pairs with the helper reversed, including 80 two-turn clarifications. Use 32 extra training-choice and 32 instruction-format batches in the latter half.',
        'Select from updates 2260/2450/2636 with the preceding trial’s frozen 70% general and 30% draft development score.',
        after_panel=check_roles)
