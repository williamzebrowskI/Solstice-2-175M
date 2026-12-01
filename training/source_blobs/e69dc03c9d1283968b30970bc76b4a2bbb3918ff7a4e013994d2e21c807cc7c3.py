"""Train short conversations with contrasting replies to yes/no and evaluate free-running histories."""
from instruction_data import pair
from sft.evaluate import generate
from sft.text_eval import reference_inference

# For each offer, an affirmative reply requires doing the offered task.
OFFERS = [
    ('I am thinking about pasta.', 'Would you like a simple sauce idea?', 'Try olive oil, garlic, and a little grated cheese.'),
    ('I need a break from my desk.', 'Would you like a quick break idea?', 'Stand up, stretch your shoulders, and walk around for a minute.'),
    ('I want to draw.', 'Would you like a drawing prompt?', 'Draw a small boat tied to a wooden dock.'),
    ('I am going for a walk.', 'Want a suggestion for something to notice?', 'See how many different bird calls you can hear.'),
    ('I have a blank notebook.', 'Would you like a writing prompt?', 'Describe one ordinary moment from today in three sentences.'),
    ('I forgot where I left my glasses.', 'Would you like a search tip?', 'Start at the last place you remember wearing them and retrace your steps.'),
    ('I am packing lunch.', 'Would you like a lunch idea?', 'Pack a cheese sandwich, an apple, and water.'),
    ('I am learning French.', 'Would you like a French word to practice?', 'Bonjour means hello in French.'),
    ('I keep losing my keys.', 'Would you like an idea for remembering them?', 'Pick one spot near the door and put your keys there each time you get home.'),
    ('I have some leftover rice.', 'Would you like a meal idea?', 'Make vegetable fried rice with peas and a scrambled egg.'),
    ('I need a name for a kitten.', 'Would you like a name suggestion?', 'Clover would be a sweet name for a kitten.'),
    ('I want to try a word game.', 'Would you like a riddle?', 'What has hands but cannot clap? A clock.'),
    ('I am putting together a grocery list.', 'Shall I suggest a few basics?', 'Start with bread, eggs, milk, and some fruit.'),
    ('I want something to read.', 'Would you like a book suggestion?', 'Try The Secret Garden for a story about friendship and a hidden garden.'),
    ('I am making a playlist.', 'Would you like a theme for it?', 'Try a rainy afternoon playlist with soft acoustic songs.'),
    ('I want to organize my room.', 'Would you like a place to start?', 'Start with one surface, such as your desk, and put away anything that belongs elsewhere.'),
]
STARTS = [('Hey!', 'Hey there!'), ('Hello!', 'Hi there!'), ('Hi', 'Hello!'), ('Good morning!', 'Good morning!')]
SOCIAL = [
    ("What's new?", "I'm here and ready to chat. What's on your mind?"),
    ("Hey, how's it going?", "Hi! I'm ready to chat. How are you doing?"),
    ("How are things?", "I'm here to help. How's your day going?"),
    ("You around?", "Yes, I'm here! What would you like to talk about?"),
    ("Just dropping by to say hi.", "Hi! It's good to hear from you."),
    ("Nothing much, just hanging out.", "Sounds like a quiet day. What do you like to do to relax?"),
    ("I don't really feel like talking.", "That's okay. You can come back whenever you like."),
    ("Hey, what's happening?", "Hi! What's on your mind?"),
    ("I'm bored.", "Want to play a word game?"),
]
# These scripted USER turns are first used after checkpoint selection. Assistant turns are generated live.
REVIEW = [
    ['hello there', 'whats up?', 'yes'],
    ['Hey there, got a minute?', 'I just got home from a long walk.', 'What did I just get back from?'],
    ['Give me one name for a pet turtle.', 'Give me a different one.', 'Which name did you suggest first?'],
    ['My mug is blue and my plate is yellow.', 'Actually, the mug is green now.', 'What color is the mug now?'],
    ['I would like a snack suggestion.', 'Something with apples, please.', 'What fruit did I ask for?'],
    ['Hi! How many seconds are in a minute?'],
]


def social_rows():
    groups={'openings':[], 'accepted':[], 'declined':[], 'clarify':[]}
    for u,a in SOCIAL:
        for g,reply in STARTS:
            groups['openings'].append(dict(messages=pair(g,reply)+pair(u,a)))
        groups['openings'].append(dict(messages=pair(u,a)))
    for g,reply in STARTS:
        for q,a in [("What's up?", "I'm ready to chat. What would you like to talk about?"),
                    ("How are you?", "I'm here and ready to help. How are you?")]:
            groups['openings'].append(dict(messages=pair(q,a)))
            groups['openings'].append(dict(messages=pair(g,reply)+pair(q,a)))
        for q in ("What should we talk about?", "What's on your mind?", "What would you like help with?"):
            for yes in ('Yep.', 'Sure.', 'yeah', 'yes'):
                groups['clarify'].append(dict(messages=pair(g,q)+pair(yes,'What would you like to talk about?')))
        for prompt,offer,answer in OFFERS:
            for pos in ('Yes, please.', 'sure', 'Yep!', 'yes'):
                groups['accepted'].append(dict(messages=pair(g,reply)+pair(prompt,offer)+pair(pos,answer)))
            for neg in ('No thanks.', 'not right now'):
                groups['declined'].append(dict(messages=pair(g,reply)+pair(prompt,offer)+pair(neg,"Okay. We can talk about something else.")))
    return groups


def rollout(model,tok,turns):
    messages=[]
    with reference_inference(model):
        for prompt in turns:
            messages.append(dict(role='user',content=prompt))
            result=generate(model,tok,messages,temperature=0,limit=80)
            messages.append(dict(role='assistant',content=result['text'],stop=result['stop_reason']))
            # The model receives the text it actually generated on the preceding turn.
            if not result["text"].strip():
                break
    return messages
