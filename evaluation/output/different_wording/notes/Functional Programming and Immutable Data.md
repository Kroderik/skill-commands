---
role: "Resource"
community_id: 1
community_topic: "Systems / programming"
node_id: 28
---

Functional programming emphasizes immutability, which means data structures cannot be changed after they are created. This approach leads to more predictable and easier-to-reason-about code, as there are no side effects from altering data in place. Immutable data is typically handled through persistent data structures that create new instances rather than modifying existing ones. In this context, memory assigned during function calls is often managed automatically, with memory being reclaimed when it is no longer referenced, reducing the risk of memory leaks. Unlike imperative programming, where memory is usually managed by the programmer and lives until explicitly freed, functional languages often rely on garbage collection to automatically reclaim memory tied to function execution, thus simplifying resource management.