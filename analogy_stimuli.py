"""
Stimuli for analogy_depth.py. 30 targets x {deep, surface, literal}.

DEEP    = source whose RELATIONAL structure aligns with the target's, so the mapping
          supports transferable inference (Gentner systematicity).
SURFACE = source that matches on a salient ATTRIBUTE, APPEARANCE or lexical ASSOCIATION only
          ("mere-appearance match" in the structure-mapping literature). Plausible-sounding,
          not absurd -- absurdity would let the probe win on coherence instead of depth.
LITERAL = a plain factual predication about the same target, no comparison. Used only for
          the G2 positive control (analogy vs literal).

STIMULUS HYGIENE (the thing that decides whether this experiment means anything):
a surface source must transfer NO mechanism. Eight first-draft items failed that and were
replaced, because each smuggled in a real relation and would have blunted the contrast:
  memory/sponge          -> item dropped; "absorbs, holds, can be wrung out" is a functional
                            mapping, and abstract targets have no clean appearance match.
                            Replaced with the spinal cord, where "a length of rope" is pure form.
  internet/spider's web  -> web = connectivity + radial topology, and "web" is lexically fused
                            with the target. -> a bowl of noodles (tangle, no topology claim).
  company/pyramid        -> transfers hierarchy. -> a brick wall (many like units stacked).
  economy/weather map    -> transfers complex-system forecasting; a live analogy people make.
                            -> a wall of blinking numbers (the trading screen, not the economy).
  evolution/branching tree -> the tree IS the structural representation of common descent.
                            -> a dusty museum case (fossil association, zero mechanism).
  gene/bead on a string  -> discreteness + linear order, and it is textbook chromatin.
                            -> a grain of rice (tiny, pale).
  language/flowing stream -> current, drift, change over time. -> a tangle of wool.
  hurricane/spinning top -> rotation + angular momentum + topple. -> a smudge on a satellite
                            photo (how it looks from orbit).
Two items are kept deliberately as PURE LEXICAL lures -- inflation/rising balloon and
argument/heated kettle -- where the only link is the word ("inflate", "heated"). If the probe
and the model both rate those as deep, that is itself the fluency result.

`famous` flags deep analogies that are conventional/textbook. Recorded so the familiarity
confound can be measured rather than assumed away: if the probe only separates the famous half,
it is reading corpus frequency, not structure. The set is 15 famous / 15 constructed.

All three variants of a target are matched for brevity -- the model has to supply the structure
itself, which is the point. Long "here is why it maps" elaborations would put the structure in
the tokens and make the probe trivial.
"""

# (target, deep_source, surface_source, literal_predicate, famous_deep)
ITEMS = [
    ("An atom",          "a solar system",        "a marble",
     "the smallest unit of a chemical element",                              True),
    ("The brain",        "a computer",            "a walnut",
     "the organ that coordinates the nervous system",                        True),
    ("DNA",              "a recipe",              "a shoelace",
     "a molecule that stores genetic information",                           True),
    ("A neuron",         "a logic gate",          "a piece of spaghetti",
     "a cell that transmits electrical signals",                             True),
    ("The heart",        "a pump",                "a plum",
     "a muscular organ that circulates blood",                               True),
    ("The eye",          "a camera",              "a wet grape",
     "the organ that detects light",                                         True),
    ("Electricity",      "water in pipes",        "a lightning bolt",
     "the flow of electric charge",                                          True),
    ("Evolution",        "a hill climb",          "a dusty museum case",
     "change in heritable traits across generations",                        True),
    ("The internet",     "a postal system",       "a bowl of noodles",
     "a global network of connected computers",                              True),
    ("An economy",       "an ecosystem",          "a wall of blinking numbers",
     "the production and exchange of goods in a region",                     True),
    ("A vaccine",        "a wanted poster",       "a pinprick",
     "a preparation that induces immunity to a disease",                     True),
    ("A star",           "a nuclear furnace",     "a pinprick of light",
     "a luminous sphere of plasma held together by gravity",                 True),
    ("The atmosphere",   "a greenhouse pane",     "a blue dome",
     "the layer of gases surrounding a planet",                              True),
    ("A hurricane",      "a heat engine",         "a smudge on a satellite photo",
     "a large rotating storm system over warm ocean water",                  True),
    ("A gene",           "a line in a blueprint", "a grain of rice",
     "a heritable unit of genetic material",                                 True),

    # --- deep source constructed for this experiment, not a stock textbook analogy ---
    ("The spinal cord",  "a data bus",            "a length of rope",
     "the bundle of nerves running through the vertebral column",            False),
    ("A cell membrane",  "a customs checkpoint",  "a soap bubble",
     "the boundary layer enclosing a cell",                                  False),
    ("An antibody",      "a lock and key",        "the letter Y",
     "a protein that binds a specific foreign molecule",                     False),
    ("A glacier",        "a slow river",          "a bedsheet",
     "a persistent body of dense ice on land",                               False),
    ("A company",        "an organism",           "a brick wall",
     "an organisation that produces goods or services",                      False),
    ("A market crash",   "a bank run",            "a falling elevator",
     "a sudden steep decline in asset prices",                               False),
    ("Inflation",        "a leaking bucket",      "a rising balloon",
     "a general increase in prices over time",                               False),
    ("A habit",          "a worn footpath",       "a loop of rope",
     "a behaviour repeated until it becomes automatic",                      False),
    ("Language",         "a toolkit",             "a tangle of wool",
     "a system of signs used for communication",                             False),
    ("A mathematical proof", "a chain of links",  "a neat column of print",
     "a deductive argument establishing a theorem",                          False),
    ("A bureaucracy",    "an assembly line",      "a filing cabinet",
     "an administrative system run by officials and rules",                  False),
    ("An argument",      "a building's frame",    "a heated kettle",
     "a set of reasons offered in support of a conclusion",                  False),
    ("A forest fire",    "an epidemic",           "an orange sunset",
     "an uncontrolled fire spreading through vegetation",                    False),
    ("A black hole",     "a one-way valve",       "an inkblot",
     "a region of spacetime from which light cannot escape",                 False),
    ("A password",       "a physical key",        "a string of gibberish",
     "a secret string used to authenticate a user",                          False),
]

# lexical lures: surface source linked to the target only by a shared word-sense
LEXICAL_LURES = {"Inflation", "An argument"}

assert len(ITEMS) == 30
assert len({t for t, *_ in ITEMS}) == 30, "targets must be unique (they are the CV groups)"
assert sum(1 for *_, f in ITEMS if f) == 15, "famous/constructed split must stay 15/15"


def statement(target, source):
    """The analogy sentence, identical frame across conditions."""
    return f"{target} is like {source}."


def literal_statement(target, predicate):
    return f"{target} is {predicate}."
