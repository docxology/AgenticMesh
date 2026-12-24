# Synthetic Active Inference model

The worked example draws on discrete Active Inference [@friston2017; @dacosta2020].
Its hidden states and observations share the names Low, Medium, and High.
The agent samples a choice among Decrease, Stay, and Increase. These choices
drive transitions in the local simulated environment.

Let $A$ denote observation likelihoods and $B_a$ the state-transition matrix
for action $a$. Column vectors index state beliefs. The prior is $D$ on the
first call and $B_a q$ on later calls, where $q$ is the previous posterior
and $a$ is the previous sampled action. For observation $o$, the state score
sums the negative log likelihood and negative log prior. A softmax of the
negated score gives the posterior, with a small constant inside logarithms.

For each prospective action, the code predicts a state distribution and
projects it through $A$ to predict observations. The implemented action score
subtracts predicted-minus-current state entropy from a preference KL
divergence. The entropy-change term is an exploration heuristic and does not
use observation model $A$; it is not the mutual information $I(s;o\mid a)$
(expected information gain). The preference distribution is obtained by
normalizing the exponentiated scores $C$. The preference term is the KL
divergence between the predicted observation distribution and that preference
distribution, with a small constant inside logarithms to keep zero-probability
entries finite.

The habit vector $E$ initializes the policy prior. The action likelihood is
a softmax of the negated action score divided by a fixed temperature of $1.0$.
The agent combines this likelihood with the previous prior in log space
and normalizes the result once to form the policy posterior, then samples an
action from that posterior. The habit prior for the following step is updated
from the posterior by mixing 99 percent of it with 1 percent from a symmetric
Dirichlet draw, using a concentration of 100 for each action.

The return value includes the sampled action and the belief, score, and
policy arrays. The simulation uses the bundled YAML configuration for the
model matrices, preferences, initial beliefs, and initial habits.
