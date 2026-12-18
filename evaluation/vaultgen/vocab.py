"""Titles -- assigned to all nodes before any prose generation.

Unique, multi-word note titles with topical vocabulary. Fully deterministic, no RNG: each MOC gets its topic's
overview title, and the other 19 notes of a topic take the first 19 entries of
the topic's bank, in bank order, against their node ids in ascending order.
Entries past the 19th are spare and go unused.

Every title has at least three words, so that it is unlikely to appear
verbatim in an unrelated body and trip the title check in prose.py.
"""

import re

import networkx as nx

_UNSAFE_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|]')

MOC_TITLES: dict[int, str] = {
    0: "Mapping the Field of Machine Learning",
    1: "An Overview of Systems and Programming",
    2: "Surveying Philosophy and Big Ideas",
    3: "A Map of Literature and Film",
    4: "The Complete Climbing Reference Guide",
    5: "An Index of Personal Journal Themes",
}

COMMUNITY_TITLE_BANKS: dict[int, list[str]] = {
    0: [  # Machine learning -- dense technical.
        "Gradient Descent and Loss Landscapes",
        "Convolutional Neural Networks for Vision",
        "Overfitting and Regularization Techniques",
        "Support Vector Machines in Practice",
        "Decision Trees and Random Forests",
        "Backpropagation Through Recurrent Networks",
        "Cross Validation and Model Selection",
        "Feature Engineering for Tabular Data",
        "Transfer Learning in Vision Models",
        "Hyperparameter Tuning with Grid Search",
        "Ensemble Methods and Boosting Algorithms",
        "Dimensionality Reduction with PCA Methods",
        "Kernel Methods and the Kernel Trick in SVMs",
        "The Bias Variance Tradeoff in Learning",
        "Attention Mechanisms in Transformer Models",
        "Versioning Model Checkpoints Across Training Runs",
        "Interpretability and Accountability in Deep Models",
        "Neural Networks as Models of Cognition",
        "Memorizing Noise Instead of Real Structure",
        # spare
        "Batch Normalization and Training Stability",
        "Reinforcement Learning and Reward Shaping",
    ],
    1: [  # Systems / programming -- technical.
        "Memory Allocation and Garbage Collection",
        "Concurrency Models and Thread Safety",
        "Compiler Optimization and Code Generation",
        "Distributed Consensus and Replication Protocols",
        "Caching Strategies for Web Services",
        "Database Indexing and Query Planning",
        "Container Orchestration with Kubernetes Clusters",
        "Network Protocols and Packet Routing",
        "Functional Programming and Immutable Data",
        "Type Systems and Static Analysis",
        "Version Control Workflows for Teams",
        "Load Balancing Across Server Clusters",
        "Asynchronous IO and Event Loops",
        "Build Systems and Dependency Management",
        "Debugging Techniques for Production Systems",
        "API Design and Backward Compatibility",
        "Understanding the Linux Kernel and OS Internals",
        "Character Encoding and Text Representation",
        "Redundancy and Graceful Degradation in Systems",
        # spare
        "Filesystem Internals and Disk Layout",
    ],
    2: [  # Philosophy / ideas -- abstract.
        "Epistemology and the Limits of Knowledge",
        "Free Will and Determinism in Ethics",
        "Phenomenology and the Structure of Experience",
        "Utilitarianism versus Deontological Ethics",
        "The Ship of Theseus and Identity",
        "Philosophy of Language and Meaning",
        "Existentialism and the Absurd Condition",
        "Social Contract Theory and Legitimacy",
        "Aesthetics and the Nature of Beauty",
        "Skepticism and the Problem of Induction",
        "Political Philosophy and Distributive Justice",
        "The Trolley Problem and Moral Intuition",
        "Cognitive Biases in Everyday Reasoning",
        "Idealized Models in Philosophy of Science",
        "Moral Responsibility for Autonomous AI Systems",
        "Hermeneutics and the Art of Interpretation",
        "Living Deliberately Through Stoic Practice",
        "Theories of Mind and Mental Representation",
        "Tacit Knowledge and Skills We Cannot Explain",
        # spare
        "Metaphysics of Personal Identity Over Time",
        "Stoicism and the Practice of Virtue",
        "Philosophy of Science and Falsifiability",
        "Consciousness and the Hard Problem",
    ],
    3: [  # Literature / film -- narrative, personal reflection.
        "Unreliable Narrators in Modern Fiction",
        "Symbolism in Twentieth Century Poetry",
        "The Hero's Journey in Epic Narrative",
        "Nonlinear Storytelling in Contemporary Film",
        "Adaptation from Novel to Screenplay",
        "Magical Realism in Latin American Fiction",
        "Memory and Nostalgia in Coming of Age Stories",
        "Tragic Structure in Shakespearean Drama",
        "Voice and Perspective in First Person Novels",
        "Cinematography and Visual Storytelling Technique",
        "The Anti-Hero in Postwar American Fiction",
        "Dystopian Futures in Speculative Fiction",
        "Irony and Satire in Political Novels",
        "Sound Design and Mood in Film",
        "Character Arcs in Serialized Television",
        "The Bildungsroman as Narrative Form",
        "Setting as Character in Regional Fiction",
        "Character Development in Fiction and Film",
        "Close Reading as a Literary Method",
        # spare
        "Ambiguity and Interpretation in Modernist Prose",
    ],
    4: [  # Climbing -- procedural, concrete.
        "Footwork Technique on Vertical Slab",
        "Crimping and Finger Strength Training",
        "Route Reading Before the First Attempt",
        "Trad Gear Placement in Cracks",
        "Redpointing Strategy for Hard Routes",
        "Belay Technique and Fall Management",
        "Dynamic Movement and Momentum Control",
        "Overhang Climbing and Core Tension",
        "Chalk Use and Skin Care",
        "Multi Pitch Logistics and Rope Management",
        "Bouldering Problems and Beta Sequences",
        "Rest Positions and Recovery on Route",
        "Flagging and Body Positioning Drills",
        "Training Periodization for Climbing Season",
        "Outdoor Ethics and Crag Etiquette",
        "Anchor Building at the Sport Crag",
        "Heel Hooks and Toe Hooks Technique",
        "When Climbing Movement Becomes Instinctive",
        "Backing Up Marginal Gear with Equalization",
        # spare
        "Mental Focus During a Crux Sequence",
        "Gear Maintenance and Rope Inspection Habits",
    ],
    5: [  # Personal / journaling -- reflective, topically diffuse.
        "Morning Pages and Daily Reflection",
        "Notes on a Difficult Conversation",
        "Thoughts After a Long Run",
        "Reflections on a Milestone Birthday",
        "A Week of Bad Sleep",
        "Rethinking a Friendship That Faded",
        "Journal Entry After the Move",
        "Sunday Evening Worries About Work",
        "Gratitude List for a Hard Month",
        "Notes from a Long Train Ride",
        "Processing a Disagreement with Family",
        "Late Night Thoughts on Ambition",
        "A Letter I Will Never Send",
        "Reflections on Slowing Down This Year",
        "Trying to Sit with Boredom",
        "Notes on Starting Therapy Again",
        "Struggling to Hold My Attention Lately",
        "Intentional Practices for Managing Daily Stress",
        "Smoothing a Messy Period Into a Story",
        # spare
        "Weekend Thoughts on Loneliness and Routine",
        "Rereading Old Journal Entries Tonight",
    ],
}


def assign_titles(G: nx.Graph, moc_by_community: dict[int, int]) -> dict[int, str]:
    titles: dict[int, str] = {}

    for c, moc in moc_by_community.items():
        titles[moc] = MOC_TITLES[c]

    for c in sorted(moc_by_community):
        members = sorted(
            n for n, d in G.nodes(data=True) if d["community_id"] == c and n != moc_by_community[c]
        )
        bank = COMMUNITY_TITLE_BANKS[c]
        assert len(bank) >= len(members), (
            f"community {c} title bank has {len(bank)} entries but needs {len(members)}"
        )
        for node, title in zip(members, bank):
            titles[node] = title

    assert len(set(titles.values())) == len(titles), "duplicate titles detected"
    for title in titles.values():
        assert not _UNSAFE_FILENAME_CHARS.search(title), f"unsafe filename character in title: {title!r}"
        assert len(title.split()) >= 3, f"title is not a >=3-word phrase: {title!r}"

    return titles
