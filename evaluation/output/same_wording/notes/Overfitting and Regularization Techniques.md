---
role: "Resource"
community_id: 0
community_topic: "Machine learning"
node_id: 2
---

Overfitting remains a critical challenge in training deep neural networks, often exacerbated by excessive layer count and neuron count per layer, which amplify model capacity control and can lead to poor generalization gap between training and testing phases. Regularization techniques aim to balance complexity and simplicity by carefully managing depth scaling and width scaling, ensuring that increasing network depth or expanding layer size does not compromise the model's ability to generalize. Nonlinear stacking through layer composition and composite transformations plays a key role in enabling effective learning, but careful attention must be given to non-linearity choice, such as ReLU variants or sigmoid alternatives, to avoid activation saturation and ensure proper gradient flow. Techniques like zeroth-order methods further aid in optimization by allowing direct search algorithms and sampling-based optimisation that do not rely on gradients, helping navigate complex loss landscapes while maintaining model generalization.