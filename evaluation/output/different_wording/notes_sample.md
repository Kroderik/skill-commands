# Notes sample -- different-wording vault

10 notes drawn at random from all 120 (`random.Random(42).sample`), then the 3 notes with the most concepts that were not already drawn (ties to the lowest node id). Each concept is shown with the side of it the note was given, the phrasings its prompt listed, and the anchor terms the gate found in the body. The concept's name is never in the prompt.

## Drawn at random

### 3. Support Vector Machines in Practice

topic 0 (Machine learning) | role: Resource | concepts: 1 | words: 108 | word-pieces: 146 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 0-04 Surrogate-Based Optimisation | high | approximate models; response surface methods; surrogate functions; model-based search; approximation-driven optimisation | surrogate functions, response surface methods, model-based search |

Support Vector Machines (SVMs) in practice often rely on efficient optimization techniques to handle complex datasets and high-dimensional spaces. While SVMs are theoretically grounded in maximizing margins between classes, their practical implementation frequently involves the use of approximate models and surrogate functions to manage computational complexity. Response surface methods and model-based search strategies are commonly employed to navigate the optimization landscape without exhaustive exploration. These approximation-driven optimization approaches allow practitioners to balance accuracy with efficiency, making SVMs viable even for large-scale problems. By leveraging these techniques, SVMs can be adapted to real-world applications where exact solutions are computationally prohibitive, enhancing their flexibility and scalability in machine learning workflows.

### 13. Kernel Methods and the Kernel Trick in SVMs

topic 0 (Machine learning) | role: Resource | concepts: 2 | words: 116 | word-pieces: 148 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 0-25 Noise Injection Techniques | high | input perturbation; label smoothing; random noise addition; stochastic augmentation; data corruption for robustness | input perturbation, label smoothing, random noise addition |
| 0-t3-04 Evaluation Metric Selection | low | picking what to measure; deciding how to judge success; figuring out what to count; selecting the right way to score; determining the right way to assess | picking what to measure |

Kernel methods in SVMs leverage the kernel trick to handle non-linearly separable data by implicitly mapping input features into a higher-dimensional space where a linear decision boundary can be found. This approach avoids the computational expense of explicitly transforming data, making it both efficient and powerful for complex classification tasks. However, the effectiveness of these models can be sensitive to input perturbation, label smoothing, or random noise addition—techniques often used in stochastic augmentation to improve robustness against data corruption. Similarly, the success of kernel methods hinges on picking what to measure and deciding how to judge success, as selecting the right way to assess model performance is critical for ensuring generalization and reliability in real-world applications.

### 14. The Bias Variance Tradeoff in Learning

topic 0 (Machine learning) | role: Resource | concepts: 4 | words: 132 | word-pieces: 170 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 0-12 Skip Connections in Deep Networks | low | jumping over layers; direct signal pathways; looping information; reusing earlier features; direct input to later layers | direct signal pathways, reusing earlier features |
| 0-t1-04 Escape from Local Minima Strategies | high | stochastic perturbation; simulated annealing; randomised restarts; escape mechanisms; exploration-enhancing noise | stochastic perturbation |
| 0-t1-08 Robustness to Input Perturbations | low | how well a model handles noisy data; model's ability to resist small changes; how sensitive the model is to input changes; model's resilience to input variations; model's resistance to input tampering | how well a model handles noisy data, model's ability to resist small changes |
| 0-t3-04 Evaluation Metric Selection | high | metric choice for assessment; selection of evaluation criteria; performance measure selection; metric suitability for task; choosing the right evaluation measure | metric choice for assessment, selection of evaluation criteria, performance measure selection |

The Bias Variance Tradeoff in Learning is fundamentally about balancing a model’s ability to fit training data and generalize to new examples, with insights from external works highlighting how architectural choices influence this balance. Techniques like jumping over layers or reusing earlier features can streamline information flow, allowing direct signal pathways that reduce redundancy while maintaining expressive power. Meanwhile, methods incorporating stochastic perturbation or randomised restarts introduce exploration-enhancing noise, helping models escape local minima and improve resilience to input variations by enhancing their ability to resist small changes. The effectiveness of these strategies often hinges on metric choice for assessment—selecting the right evaluation criteria ensures that a model’s performance is measured in ways that align with its intended use, reinforcing how well it handles noisy data and maintains stability under input tampering.

### 17. Interpretability and Accountability in Deep Models

topic 0 (Machine learning) | role: Resource | concepts: 1 | words: 120 | word-pieces: 142 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 0-04 Surrogate-Based Optimisation | low | proxy representations; surface fitting techniques; stand-in functions; guided exploration; estimate-based search | proxy representations, guided exploration, estimate-based search |

Interpretability and accountability in deep models are critical for ensuring trust and reliability in machine learning systems. A key challenge lies in understanding how these complex models make decisions, especially when they operate as black boxes. Recent work emphasizes the importance of proxy representations and surface fitting techniques to approximate model behavior without fully exposing its internal mechanics. Stand-in functions are used to simulate or replace parts of a model for analysis, while guided exploration and estimate-based search help uncover hidden patterns and biases. These approaches enable more transparent decision-making processes, allowing stakeholders to assess fairness, reliability, and compliance with ethical standards. By integrating such methods into model development, practitioners can enhance accountability and foster greater confidence in AI systems.

### 28. Functional Programming and Immutable Data

topic 1 (Systems / programming) | role: Resource | concepts: 1 | words: 116 | word-pieces: 143 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 1-29 Stack vs. heap allocation | low | memory assigned during function calls; memory managed by the programmer; memory that lives until explicitly freed; memory that is automatically reclaimed; memory tied to function execution | memory assigned during function calls, memory managed by the programmer |

Functional programming emphasizes immutability, which means data structures cannot be changed after they are created. This approach leads to more predictable and easier-to-reason-about code, as there are no side effects from altering data in place. Immutable data is typically handled through persistent data structures that create new instances rather than modifying existing ones. In this context, memory assigned during function calls is often managed automatically, with memory being reclaimed when it is no longer referenced, reducing the risk of memory leaks. Unlike imperative programming, where memory is usually managed by the programmer and lives until explicitly freed, functional languages often rely on garbage collection to automatically reclaim memory tied to function execution, thus simplifying resource management.

### 31. Load Balancing Across Server Clusters

topic 1 (Systems / programming) | role: Fleeting | concepts: 1 | words: 115 | word-pieces: 142 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 1-09 Deadlock avoidance techniques | low | preventing gridlock; checking for cycles; acquiring in sequence; breaking loops; ensuring linear access | preventing gridlock, checking for cycles, acquiring in sequence |

Load balancing across server clusters is a delicate dance of distributing traffic efficiently while avoiding bottlenecks that could bring the entire system to a halt. One thing that consistently comes to mind is the importance of preventing gridlock—ensuring that no single node becomes overwhelmed while others sit idle. This requires careful orchestration, like checking for cycles in request routing and acquiring resources in sequence to break loops that might otherwise form. Ensuring linear access to shared components can help maintain stability, even under heavy load. It's not just about spreading the workload evenly; it's about maintaining a flow that's predictable and manageable, preventing the kind of chaos that arises when systems spiral into self-inflicted congestion.

### 35. API Design and Backward Compatibility

topic 1 (Systems / programming) | role: Fleeting | concepts: 2 | words: 127 | word-pieces: 162 | attempts: 4

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 1-02 State transition management | high | state machine design; transition handling; finite state encapsulation; contextual state switching; stateful behavior | state machine design, transition handling |
| 1-27 Memory fragmentation mitigation | low | wasted space between used memory blocks; ways to arrange memory for better use; reorganizing memory to reduce gaps; grouping memory for efficient use; keeping track of available memory regions | wasted space between used memory blocks |

Designing APIs with backward compatibility in mind often involves considering how state transitions and memory management interact, especially when dealing with systems that evolve over time. When an API relies on state machine design, ensuring that new versions don't break existing implementations requires careful handling of transition paths and the encapsulation of finite states—this becomes even more critical when stateful behavior depends on memory layouts that might change. Memory fragmentation, such as wasted space between used blocks, can complicate this further by introducing performance bottlenecks that aren't immediately obvious in the API layer. Thoughtful arrangement of memory, like grouping allocations or reorganizing regions to minimize gaps, can help maintain both efficient execution and compatibility, allowing state transitions to occur smoothly without unintended side effects from underlying changes.

### 81. Crimping and Finger Strength Training

topic 4 (Climbing) | role: Fleeting | concepts: 0 | words: 113 | word-pieces: 142 | attempts: 1

_no assigned concepts_ (no intra links)

Crimping is such a specific and intense part of climbing that it really makes you focus on finger strength in a way nothing else does. I've been working on campus board exercises more, trying to build up the small muscles in my fingers that aren't usually engaged in regular climbing. It's tough, but I can feel the difference already—my fingers are holding better on tiny edges and crimps. I'm also paying more attention to how I use my fingers during climbs, trying to distribute pressure more evenly rather than relying on just one or two fingers. It's a slow process, but I think it's essential for improving both my technique and overall strength.

### 86. Belay Technique and Fall Management

topic 4 (Climbing) | role: Resource | concepts: 3 | words: 149 | word-pieces: 183 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 4-04 Climbing Footwork Techniques | high | foot placement; climbing foot technique; toe and heel use; foot positioning; climbing footwork strategy | foot placement, foot positioning |
| 4-16 Climbing Harness Adjustment Techniques | high | harness fit optimization; leg loop tensioning; pelvic support alignment; chest strap positioning; harness adjustment protocols | harness fit optimization, pelvic support alignment |
| 4-28 Climbing Emergency Evacuation Procedures | high | rescue protocols for climbers; emergency descent methods; climbing evacuation strategies; safety exit planning; rescue route preparation | rescue protocols for climbers, emergency descent methods, climbing evacuation strategies |

Effective belay technique and fall management are critical components of safe climbing, beginning with precise foot placement and climbing foot technique. Proper use of the toe and heel, along with thoughtful foot positioning and a well-considered climbing footwork strategy, not only enhances grip and balance but also reduces the likelihood of falls by promoting efficient movement on the rock. These techniques are further supported by harness fit optimization, where leg loop tensioning, pelvic support alignment, and proper chest strap positioning ensure that the climber remains secure and comfortable, allowing for better control during both climbing and fall scenarios. In the event of a fall or emergency, thorough knowledge of rescue protocols for climbers—including emergency descent methods, climbing evacuation strategies, and safety exit planning—can mean the difference between a manageable situation and a serious incident, underscoring the importance of preparing rescue routes in advance as part of any climbing plan.

### 94. Training Periodization for Climbing Season

topic 4 (Climbing) | role: Resource | concepts: 2 | words: 123 | word-pieces: 155 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 4-06 Alpine Route Selection Criteria | low | choosing the best way up; checking if the path is safe; how weather affects the climb; looking at the ground to decide; making sure the snow won't fall | choosing the best way up, checking if the path is safe, how weather affects the climb |
| 4-20 Climbing Anchor Building Methods | low | ways to make a secure anchor; how strong the anchor is; making sure the anchor is safe; choosing the right materials for the anchor; where to put the anchor for best support | ways to make a secure anchor, making sure the anchor is safe |

Training periodization for climbing season involves structuring training phases to align with both the climber's goals and the environmental conditions they will face. Just as a climber must choose the best way up, checking if the path is safe, considering how weather affects the climb, looking at the ground to decide, and making sure the snow won't fall, so too must training be carefully planned to match the demands of the climbing season. Similarly, ensuring a secure anchor—assessing how strong the anchor is, making sure it's safe, choosing the right materials, and placing it where it offers the best support—mirrors the need for structured, phased training that builds strength, endurance, and technical skills in alignment with the specific challenges of each climbing season.

## Most concepts

### 2. Overfitting and Regularization Techniques

topic 0 (Machine learning) | role: Resource | concepts: 5 | words: 204 | word-pieces: 247 | attempts: 21 | **capped**

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 0-11 Depth and Width Trade-offs in Network Design | low | number of layers in a network; how many nodes per layer; balancing complexity and simplicity; increasing network depth; expanding layer size | number of layers in a network, balancing complexity and simplicity |
| 0-13 Activation Function Selection | low | types of nonlinear transformations; ways to introduce non-linearity; how to avoid flat regions; ways to control signal strength; how gradients pass through layers | **MISSING** |
| 0-t1-05 Derivative-Free Optimisation Approaches | low | optimising without calculating slopes; using trial and error to find better points; searching by trying different values; finding good solutions without derivatives; learning by exploring the space directly | **MISSING** |
| 0-t1-06 Generalization Gap Analysis | low | difference in results between training and testing; how well a model adapts to new data; mismatch between training and real-world performance; gap between what the model learns and what it can do; model's ability to handle unseen data | how well a model adapts to new data |
| 0-t1-15 Nonlinear Layer Composition | low | chaining transformations; layer stacking; building from nonlinear steps; linking nonlinear units; sequential processing blocks | chaining transformations, layer stacking, building from nonlinear steps |

Overfitting occurs when a machine learning model captures the noise in training data rather than the underlying patterns, leading to poor generalization on unseen data. Regularization techniques help mitigate this by imposing constraints that encourage simpler models. The number of layers and nodes per layer directly influence a model's capacity—increasing network depth or expanding layer size can enhance representational power but risks overfitting if not balanced with simplicity. Introducing nonlinear transformations through activation functions allows the model to learn complex patterns while avoiding flat regions that hinder gradient flow. Techniques like dropout and weight decay act as regularizers by limiting the model’s reliance on any single feature or pathway. Additionally, methods such as stochastic gradient descent with momentum or optimization strategies that do not rely on calculating slopes—like evolutionary algorithms—can help find good solutions without getting trapped in local minima. The effectiveness of these approaches is often measured by how well the model performs on test data compared to training data, highlighting the gap between what the model learns and its ability to adapt to new scenarios. By carefully chaining transformations through layer stacking and building from nonlinear steps, models can achieve a balance between complexity and generalization, ensuring they handle unseen data effectively.

### 27. Network Protocols and Packet Routing

topic 1 (Systems / programming) | role: Resource | concepts: 5 | words: 163 | word-pieces: 199 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 1-07 Data race detection strategies | high | instrumentation of memory access; static analysis of concurrency; dynamic race detection; thread interleaving inspection; memory consistency verification | static analysis of concurrency, dynamic race detection, memory consistency verification |
| 1-13 Code generation from AST | low | converting syntax trees to output; generating instructions from structure; outputting code from tree traversal; mapping abstract syntax to concrete form; transforming structure into executable | generating instructions from structure |
| 1-21 Consistency enforcement in replicated data | high | replication consistency; quorum-based agreement; write consistency levels; data versioning; replica synchronization | quorum-based agreement |
| 1-t1-02 Modular decomposition of responsibilities | high | single responsibility principle; component separation; functional decomposition; modular encapsulation; separation of concerns | component separation, functional decomposition |
| 1-t1-05 Reusability through generic templates | low | writing code that works for many cases; making parts work with different types; building flexible code structures; code that adapts to different inputs; designing for multiple scenarios | building flexible code structures |

The work explores how modern systems can ensure correctness and flexibility through a combination of rigorous analysis and adaptable design. It emphasizes the importance of instrumentation of memory access and dynamic race detection to uncover concurrency issues, while static analysis of concurrency and thread interleaving inspection provide complementary insights into program behavior. Memory consistency verification ensures that data remains coherent across threads. In parallel, the text highlights techniques for transforming abstract syntax into executable code through tree traversal and instruction generation, showcasing how structure can be mapped to concrete form. These processes are supported by principles like separation of concerns and modular encapsulation, which help in building systems that are both robust and flexible. The discussion also touches on replication consistency and quorum-based agreement, showing how data versioning and replica synchronization maintain integrity across distributed environments. Ultimately, the piece advocates for writing code that adapts to various scenarios, using component separation and functional decomposition to create systems that are both reliable and extensible.

### 47. Social Contract Theory and Legitimacy

topic 2 (Philosophy / ideas) | role: Resource | concepts: 5 | words: 154 | word-pieces: 187 | attempts: 1

| concept | side | phrasings given | anchor found in the body |
|---|---|---|---|
| 2-02 Consequentialist Evaluation | high | consequentialist evaluation; outcome-based judgment; moral worth by result; teleological ethics; effect-driven morality | consequentialist evaluation, outcome-based judgment |
| 2-03 Deontological Duty | low | required behavior; moral must; ethics of rules; what one must do; prescribed conduct | required behavior, what one must do |
| 2-05 Moral Relativism | low | morals vary by culture; no universal right; ethics depend on context; moral differences; norms change with time | morals vary by culture, ethics depend on context |
| 2-14 Possibility and Necessity | high | modal structure; necessary truths; contingent facts; modal distinctions; logical necessity | modal structure, necessary truths |
| 2-22 Artistic Expression as Communication | high | non-verbal communication; symbolic representation; emotional conveyance; cultural transmission; expressive medium | non-verbal communication, symbolic representation |

The source explores how legitimacy in social contract theory is not solely derived from the consent of the governed but also from the moral and practical outcomes of the agreements formed. It argues that the legitimacy of a political structure hinges on consequentialist evaluation, where the moral worth of a contract is judged by its results rather than its intentions, emphasizing outcome-based judgment and effect-driven morality. Yet, it acknowledges that required behavior—what one must do—often emerges from ethical rules that are not universally fixed, as morals vary by culture and ethics depend on context, suggesting that norms change with time. The discussion also touches on modal structure, distinguishing between necessary truths and contingent facts, to highlight how certain moral principles may be logically necessary while others are culturally contingent. Furthermore, it notes the role of non-verbal communication in conveying moral expectations, serving as a symbolic representation and expressive medium for cultural transmission of values.
