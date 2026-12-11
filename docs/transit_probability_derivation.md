# Transit probability through a staged membrane: milestone chain and wobble path sum

This note computes the probability that a permeant which enters the membrane from one water layer reaches the other water layer. The inputs are the crossing probabilities of the three staged ∞RETIS runs: entry, internal and escape. Two derivations are given:

1. **Milestone chain (Method 1).** A first-step analysis of a Markov chain on the milestones. This is what `transit_probability` in `src/chiroflux/permeation_process.py` and the patched `FE_analysis.ipynb` notebooks compute.
2. **Wobble path sum (Method 2).** A sum over the paths that wobble back and forth at each milestone, taken from the handwritten derivation. It leaves out the paths that cross back from the second milestone to the first.

**Summary**

- **Common ground.** Both methods rest on the same assumption, memory loss at the milestones, and use the same five crossing probabilities. Neither needs fluxes. Neither needs leaflet symmetry, except to fill in two of the five probabilities.
- **Method 2 is part of Method 1.** Method 2 counts only the successful paths that never return from $M_2$ to $M_1$. Adding the paths that do return turns it into Method 1 exactly: $P_\text{wobble} = (1-r)\,P_\text{transit}$ with $0 \le r < 1$.
- **When they differ.** The two agree when crossing the centre is harder than leaving through the head groups. For free proline, $r \approx 10^{-4}$. They differ when crossing the centre is not the hardest step: for Pro-yne, Method 2 is 2.8× too low for L and 1.4× for D. With no central barrier at all, Method 2 goes to zero while the correct answer goes to $a/2$.
- **Dependence on staging.** Method 2 also depends on where the milestones are placed, which a physical result must not do. Method 1 is exact within the shared assumption for any free-energy profile, any number of stages and any milestone placement.

---

## 1. Setup

### 1.1 Milestones and stages

The order parameter $\lambda$ is the permeant's position along the membrane normal, measured from the bilayer centre in Å (OP_Lamb). There are four milestones:

| milestone | $\lambda$ (Å) | region |
|---|---|---|
| $A$ | −25 | water, entry side |
| $M_1$ | −13.5 | glycerol region of the entry leaflet |
| $M_2$ | +13.5 | glycerol region of the exit leaflet |
| $B$ | +25 | water, exit side |

The three stages cover these intervals:
- entry: $[A, M_1]$
- internal: $[M_1, M_2]$
- escape: $[M_2, B]$

### 1.2 The quantity computed

$P_\text{transit}$ is the probability that a trajectory which has just crossed $A$ into the membrane reaches $B$ before it crosses $A$ again. The permeability is (Ghysels et al., Phys. Rev. Research 3, 033068, 2021)

$$P = \frac{\xi\,\Delta z}{\tau_\text{ref}}\;P_\text{transit}.$$

The prefactor $\xi\Delta z/\tau_\text{ref}$ is set by the water layer next to $A$ and has units of velocity. $P_\text{transit}$ is the fraction of crossings of $A$ that end at $B$.

### 1.3 Excursions

Every time the permeant crosses a milestone, it starts an **excursion** in its direction of travel. The excursion ends at whichever of these comes first:

- **success:** the permeant crosses the next milestone in the same direction;
- **failure:** the permeant crosses the same milestone again, the other way.

$\lambda$ changes continuously, so an excursion cannot skip a milestone. This has two consequences:

1. **After a failure**, the permeant is at the same milestone but heading the other way, so an excursion in the opposite direction starts at once. At a milestone, excursions alternate in direction until one of them succeeds. In other words, the permeant **wobbles** at the milestone.
2. **After a success**, the permeant is at the next milestone, still heading the same way.

The state of the permeant is therefore a milestone *together with* a direction.

### 1.4 The five crossing probabilities

| symbol | excursion | counts as success | taken from |
|---|---|---|---|
| $a$ | from $A$ toward $M_1$ | reaches $M_1$ before recrossing $A$ | entry stage |
| $f_1$ | from $M_1$ toward $M_2$ (inward) | reaches $M_2$ before recrossing $M_1$ | internal stage |
| $f_2$ | from $M_2$ toward $B$ (outward) | reaches $B$ before recrossing $M_2$ | escape stage |
| $b_1$ | from $M_1$ toward $A$ (outward) | reaches $A$ before recrossing $M_1$ | not simulated |
| $b_2$ | from $M_2$ toward $M_1$ (inward) | reaches $M_1$ before recrossing $M_2$ | not simulated |

Each entry is the TIS crossing probability $P(\lambda_\text{end} \mid \lambda_\text{start})$ of a stage that runs from the start milestone to the end milestone. That is the probability that a path which has just crossed $\lambda_\text{start}$ reaches $\lambda_\text{end}$ before it recrosses $\lambda_\text{start}$.

$f$ stands for forward (toward $B$) and $b$ for backward (toward $A$). The code uses the same names: `transit_probability(forward=[a, f1, f2], backward=[b1, b2])`.

**Leaflet symmetry.** Consider a 180° rotation about an axis that lies in the membrane plane:
- it maps $\lambda \to -\lambda$ and swaps the two leaflets;
- it is a proper rotation, so it does not change the permeant's chirality.

If the two leaflets have the same composition, the rotated system has the same statistics. Here each leaflet has 55 DOPC + 11 POPC, in both the L and the D free-proline starting structures. Symmetry then gives two identities:

- **$b_1 = f_2$.** The outward excursion over $[-25, -13.5]$ has the same probability as the outward excursion over $[+13.5, +25]$.
- **$b_2 = f_1$.** The inward excursion from $+13.5$ to $-13.5$ has the same probability as the inward excursion from $-13.5$ to $+13.5$.

So in the symmetric case three numbers are enough:

$$P_A = a,\qquad P_M = f_1 = b_2,\qquad P_B = f_2 = b_1.$$

In the Pro-yne notebooks the same three numbers are called $P_A$, $P_C$, $P_D$.

### 1.5 Assumptions

- **(M) Memory loss at $M_1$ and $M_2$.** Once the permeant has crossed a milestone, the outcome of the excursion it starts depends only on the milestone and the direction, not on how the permeant got there. Successive excursions are then independent, with the probabilities in the table. Both methods need this.
- **(S) Leaflet symmetry.** This is used only to set $b_1 = f_2$ and $b_2 = f_1$. Without symmetry, $b_1$ and $b_2$ have to be measured with two extra RETIS stages and passed with `-pcross-back`. Every formula below is first written for general $b_1$ and $b_2$.
- **No permanent trapping.** Every excursion ends eventually, which is true for any finite barrier.

### 1.6 The chain

Until it is absorbed at $A$ or $B$, the permeant is in one of four states, written (milestone, heading):

```
            f₁                          f₂
 (M₁,→B) ─────────────► (M₂,→B) ─────────────► B
   ▲    │                 ▲    │
1−b₁│    │1−f₁         1−b₂│    │1−f₂
   │    ▼                 │    ▼
 (M₁,→A) ◄───────────── (M₂,→A)
   │            b₂
   │ b₁
   ▼
   A
```

A permeant that has just left $A$ enters the chain at $(M_1,{\to}B)$ with probability $a$. Otherwise it returns to $A$ and contributes nothing.

Both methods compute the probability that the chain, started at $(M_1,{\to}B)$, ends at $B$, and multiply it by $a$. They differ only in which paths through the chain they count.

---

## 2. Method 1: milestone chain

### 2.1 Unknowns

Let $q_{iX}$ be the probability that the permeant reaches $B$ before $A$, given that it has just crossed $M_i$ heading toward $X$:

| unknown | state |
|---|---|
| $q_{1B}$ | just crossed $M_1$, heading toward $B$ (inward) |
| $q_{1A}$ | just crossed $M_1$, heading toward $A$ (outward) |
| $q_{2B}$ | just crossed $M_2$, heading toward $B$ (outward) |
| $q_{2A}$ | just crossed $M_2$, heading toward $A$ (inward) |

On reaching $A$, $q = 0$; on reaching $B$, $q = 1$. The unknown we need is $q_{1B}$, the committor at $M_1$.

### 2.2 First-step equations

Condition on the outcome of the excursion that has just started. By (M), what happens afterwards depends only on the state the excursion leaves the permeant in. The law of total probability therefore gives one equation per state:

$$q_{1B} = f_1\,q_{2B} + (1-f_1)\,q_{1A} \tag{1}$$

$$q_{1A} = b_1\cdot 0 + (1-b_1)\,q_{1B} \tag{2}$$

$$q_{2B} = f_2\cdot 1 + (1-f_2)\,q_{2A} \tag{3}$$

$$q_{2A} = b_2\,q_{1A} + (1-b_2)\,q_{2B} \tag{4}$$

$$P_\text{transit} = a\,q_{1B} \tag{5}$$

How to read equation (1): the permeant is at $M_1$ heading inward. Either the excursion reaches $M_2$ (probability $f_1$) and leaves the permeant at $M_2$ heading toward $B$, or it fails and the permeant is back at $M_1$ heading toward $A$. Equations (2) to (4) read the same way, each using one row of the table in Section 1.4.

These are four linear equations in four unknowns. The next four steps solve them.

### 2.3 Step 1: the loop at $M_1$

Substitute (2) into (1):

$$q_{1B} = f_1\,q_{2B} + (1-f_1)(1-b_1)\,q_{1B}.$$

Move the $q_{1B}$ term to the left:

$$q_{1B}\,\bigl[1-(1-f_1)(1-b_1)\bigr] = f_1\,q_{2B}.$$

Define

$$S_1 \equiv 1-(1-f_1)(1-b_1) = f_1 + b_1 - f_1 b_1,$$

so that

$$S_1\,q_{1B} = f_1\,q_{2B}. \tag{6}$$

*Meaning.* One round at $M_1$ is an inward attempt, followed by an outward attempt if the inward one fails. A round has three possible outcomes:
- reach $M_2$: probability $f_1$;
- reach $A$: probability $(1-f_1)\,b_1$;
- end up back at $(M_1,{\to}B)$: probability $(1-f_1)(1-b_1)$.

$S_1$ is therefore the probability that a round ends the wobble, and $f_1/S_1$ is the probability that the wobble ends toward $M_2$. Section 3.3 obtains the same factor by summing over the number of rounds.

### 2.4 Step 2: the loop at $M_2$

Substitute (4) into (3):

$$q_{2B} = f_2 + (1-f_2)\,b_2\,q_{1A} + (1-f_2)(1-b_2)\,q_{2B}.$$

Move the $q_{2B}$ term to the left and define

$$S_2 \equiv 1-(1-f_2)(1-b_2) = f_2 + b_2 - f_2 b_2,$$

which gives

$$S_2\,q_{2B} = f_2 + (1-f_2)\,b_2\,q_{1A}. \tag{7}$$

*Meaning.* One round at $M_2$ is an outward attempt, followed by an inward attempt if the outward one fails. The wobble at $M_2$ ends in one of two ways:
- at $B$, with probability $f_2/S_2$; there $q = 1$;
- at $M_1$ heading toward $A$, with probability $(1-f_2)\,b_2/S_2$; there $q = q_{1A}$.

The second term of (7) is the **return from $M_2$ to $M_1$**. It is exactly the term that Method 2 leaves out.

### 2.5 Step 3: one equation for $q_{1B}$

Equation (7) still contains $q_{2B}$ and $q_{1A}$. Express both in terms of $q_{1B}$:
- from (6): $q_{2B} = (S_1/f_1)\,q_{1B}$;
- from (2): $q_{1A} = (1-b_1)\,q_{1B}$.

Insert them into (7):

$$\frac{S_1 S_2}{f_1}\,q_{1B} = f_2 + (1-f_2)\,b_2\,(1-b_1)\,q_{1B}.$$

Multiply by $f_1$ and collect the $q_{1B}$ terms:

$$q_{1B}\,\bigl[S_1S_2 - f_1\, b_2\, (1-b_1)(1-f_2)\bigr] = f_1 f_2. \tag{8}$$

### 2.6 Step 4: simplify

Write $S_1 = b_1 + f_1(1-b_1)$ and $S_2 = f_2 + b_2(1-f_2)$, and multiply out:

$$S_1 S_2 = b_1 f_2 + b_1 b_2(1-f_2) + f_1 f_2(1-b_1) + f_1 b_2 (1-b_1)(1-f_2).$$

The last term cancels the term subtracted in (8). The bracket in (8) is therefore

$$D \equiv b_1 f_2 + b_1 b_2 (1-f_2) + f_1 f_2 (1-b_1),$$

and

$$q_{1B} = \frac{f_1 f_2}{D},\qquad
\boxed{P_\text{transit} = \frac{a\,f_1 f_2}{b_1 f_2 + b_1 b_2(1-f_2) + f_1 f_2(1-b_1)}} \tag{9}$$

**Edge cases.**
- **$f_1 = 0$.** Step 3 divided by $f_1$. If $f_1 = 0$, equations (1) and (2) give $q_{1B} = 0$ directly, and (9) gives the same.
- **$D = 0$.** This happens only when the permeant can be trapped forever between the milestones, for example when $b_1 = f_2 = 0$. Assumption (M) together with finite barriers excludes this.

### 2.7 Symmetric bilayer

Set $b_1 = f_2 = P_B$ and $b_2 = f_1 = P_M$. Then

$$D = P_B^2 + P_B P_M (1-P_B) + P_M P_B (1-P_B) = P_B\,\bigl[P_B + 2P_M(1-P_B)\bigr],$$

and the numerator is $P_A P_M P_B$, so

$$P_\text{transit} = \frac{P_A\,P_M}{P_B + 2P_M(1-P_B)}. \tag{10}$$

In the symmetric case $S_1 = S_2 = S$, so Step 4 can also be done as a difference of squares:

$$S^2 - [P_M(1-P_B)]^2 = [S - P_M(1-P_B)]\,[S + P_M(1-P_B)] = P_B\,[P_B + 2P_M(1-P_B)].$$

### 2.8 Any number of stages

The same first-step analysis works on milestones $m_0 < m_1 < \dots < m_N$. It is solved one stage at a time by the PPTIS recursion (Moroni, Bolhuis and van Erp, J. Chem. Phys. 120, 4055, 2004), which `transit_probability` implements. The recursion carries two quantities:
- $T_i$: the probability of reaching $m_i$ before falling back across $m_0$;
- $Q_i$: the probability that a backward excursion from $m_i$ gets back across $m_0$ before returning to $m_i$.

At each stage it lumps everything behind $m_i$ into the single number $Q_i$. That is why it stays exact for any $N$.

For three stages, `forward = [a, f1, f2]` and `backward = [b1, b2]`, and the recursion runs as follows:

- Start: $T_1 = a$, $Q_1 = b_1$.
- After the internal stage: $T_2 = a f_1/S_1$ and $Q_2 = b_1 b_2/S_1$.
- After the escape stage: $T_3 = \dfrac{T_2\, f_2}{f_2 + Q_2 - f_2 Q_2} = \dfrac{a\, f_1 f_2}{S_1 f_2 + b_1 b_2 (1-f_2)}$.

Since $S_1 f_2 = b_1 f_2 + f_1 f_2 (1-b_1)$, this is (9).

---

## 3. Method 2: wobble path sum

### 3.1 Idea

The handwritten derivation uses the letters $A, B, C, D$. In this note's notation:

| page | this note |
|---|---|
| $A,\ B,\ C,\ D$ | $A,\ M_1,\ M_2,\ B$ |
| $P_{A\to B}$ | $a$ |
| $P_{B\to C}$ | $f_1$ |
| $P_{B\to A}$ | $b_1$ |
| $P_{C\to D}$ | $f_2$ |
| $P_{C\to B}$ | $b_2$ |

The method follows a successful permeant through three phases, treats them as independent, and multiplies their probabilities:

1. reach $M_1$;
2. wobble at $M_1$ until leaving toward $M_2$;
3. wobble at $M_2$ until leaving toward $B$.

A permeant whose inward excursion from $M_2$ succeeds, so that it crosses back to $M_1$, is dropped. The page justifies this as "very improbable to backcross".

### 3.2 Step 1: reach $M_1$

This has probability $a$.

### 3.3 Step 2: wobble at $M_1$

The permeant starts at $(M_1,{\to}B)$. A failed round consists of an inward attempt that fails (probability $1-f_1$), then an outward attempt that fails (probability $1-b_1$), which returns the permeant to $(M_1,{\to}B)$.

The probability of exactly $k$ failed rounds followed by a successful inward attempt is $[(1-f_1)(1-b_1)]^k f_1$. A round in which the outward attempt succeeds takes the permeant to $A$. Such paths fail, so they are not counted.

Sum the geometric series. It converges because $0 \le (1-f_1)(1-b_1) < 1$ unless $f_1 = b_1 = 0$:

$$\sum_{k=0}^{\infty}\bigl[(1-f_1)(1-b_1)\bigr]^k f_1 = \frac{f_1}{1-(1-f_1)(1-b_1)} = \frac{f_1}{S_1}.$$

This is Step 1 of Method 1, done as a sum instead of an equation.

### 3.4 Step 3: wobble at $M_2$, without returns

The permeant starts at $(M_2,{\to}B)$. A failed round consists of an outward attempt that fails ($1-f_2$), then an inward attempt that fails ($1-b_2$). Summing over $l$ failed rounds followed by a successful outward attempt:

$$\sum_{l=0}^{\infty}\bigl[(1-f_2)(1-b_2)\bigr]^l f_2 = \frac{f_2}{S_2}.$$

**What is left out.** Rounds in which the inward attempt *succeeds* are not counted; they have probability $(1-f_2)\,b_2$ per round. These permeants arrive at $M_1$ heading toward $A$. They can still bounce at $M_1$, come back and reach $B$.

In Method 1 these paths are the term $(1-f_2)\,b_2\,q_{1A}$ in equation (7). Step 3 of Method 2 is equation (7) with $q_{1A}$ set to zero.

### 3.5 Result

$$P_\text{wobble} = a\,\frac{f_1}{S_1}\,\frac{f_2}{S_2} = \frac{a\,f_1 f_2}{(f_1+b_1-f_1b_1)(f_2+b_2-f_2b_2)}. \tag{11}$$

With symmetry this becomes

$$P_\text{wobble} = \frac{P_A P_M P_B}{(P_M+P_B-P_MP_B)^2}. \tag{12}$$

Equation (11) is the last line of the handwritten page.

### 3.6 Completing the sum

Sort the successful paths by $m$, the number of returns from $M_2$ to $M_1$. Method 2 counts only the class $m = 0$.

Each additional return repeats the same cycle, made of three pieces:

| piece | probability |
|---|---|
| the wobble at $M_2$ ends with a return to $M_1$, heading toward $A$ | $(1-f_2)\,b_2/S_2$ |
| the outward attempt at $M_1$ fails, so the permeant heads inward again | $1-b_1$ |
| the wobble at $M_1$ ends toward $M_2$ | $f_1/S_1$ |

So each return multiplies the path probability by

$$r = \frac{f_1\, b_2\, (1-b_1)(1-f_2)}{S_1 S_2},$$

and the probability of success with exactly $m$ returns is $P_\text{wobble}\,r^m$. Summing over $m$:

$$\sum_{m=0}^\infty P_\text{wobble}\,r^m = \frac{P_\text{wobble}}{1-r} = \frac{a\, f_1 f_2}{S_1S_2 - f_1 b_2(1-b_1)(1-f_2)},$$

which is equation (8), and hence (9).

**The complete path sum is Method 1.** The two results are related by

$$P_\text{wobble} = (1-r)\,P_\text{transit},\qquad 0 \le r < 1. \tag{13}$$

With symmetry, $r = [P_M(1-P_B)/S]^2$.

The crossed-out correction term on the page multiplies by $f_1 b_2$ for each return. The full factor per return is $r$, which also contains:
- the two wobbles, $1/S_1$ and $1/S_2$;
- the two bounces, $(1-b_1)$ and $(1-f_2)$.

---

## 4. Similarities

- **Same physical model.** Both assume memory loss at the milestones, (M), and use the same five probabilities. Neither uses fluxes; the flux enters only through the prefactor.
- **Neither needs symmetry.** Both have general forms, (9) and (11). Leaflet symmetry only supplies $b_1$ and $b_2$.
- **Same treatment of the wobble at one milestone.** Both use the geometric series over failed rounds and the same loop factors $S_1$ and $S_2$. Method 2's steps 2 and 3 are Method 1's steps 1 and 2, with one term removed from step 2.
- **Same limits when returns are rare.**
  - Without recrossing ($f_1 = f_2 = 1$), both give $a$.
  - With a dominant central barrier, both give $a f_1/b_1$; see Section 5.3.
- **Same range.** Both lie between 0 and $a$, increase with $f_1$ and $f_2$, and decrease with $b_1$ and $b_2$ when each is varied on its own.

## 5. Differences

### 5.1 Which paths are counted

Method 1 counts every path that reaches $B$ before $A$. Method 2 counts only paths with $m = 0$. Equation (13) therefore makes Method 2 a strict lower bound. It is exact only when $r = 0$, that is when $f_1 = 0$, $b_2 = 0$, $b_1 = 1$ or $f_2 = 1$.

### 5.2 When the difference is small

Written as a product,

$$r = \underbrace{\frac{f_1}{S_1}}_{\text{wobble at } M_1 \text{ ends inward}}\times\underbrace{\frac{(1-f_2)\,b_2}{S_2}}_{\text{wobble at } M_2 \text{ ends with a return}}\times\underbrace{(1-b_1)}_{\text{bounce at } M_1}.$$

$r \ll 1$ when either of the first two factors is small:

- **$f_1 \ll b_1$:** a permeant at $M_1$ is much more likely to fall back into the water than to cross the centre; or
- **$b_2 \ll f_2$:** a permeant at $M_2$ is much more likely to escape than to cross back.

With symmetry both conditions read $P_M \ll P_B$: crossing the centre is harder than leaving through the head groups.

"Backcrossing is improbable" must therefore be judged by comparing $b_2$ with $f_2$, not $b_2$ with 1, because both excursions start at $M_2$ and compete. In the L Pro-yne run $b_2 = P_M \approx 3\times10^{-5}$ is tiny, yet four times larger than $f_2 = P_B \approx 7\times10^{-6}$.

Among successful paths, the mean number of returns is $r/(1-r)$.

### 5.3 Limits

| regime | condition | Method 1 | Method 2 |
|---|---|---|---|
| no recrossing at the milestones | $f_1 = f_2 = 1$ | $a$ | $a$ |
| central barrier | $f_1 \ll b_1$, $b_2 \ll f_2$ | $a f_1/b_1$ | $a f_1/b_1$ |
| no central barrier | $b_1 \ll f_1$, $f_2 \ll b_2$ | $\dfrac{a f_1 f_2}{b_1 b_2 + f_1 f_2}$, symmetric: $a/2$ | $a f_2/b_2$, symmetric: $a P_B/P_M \to 0$ |

**No central barrier, Method 1.** Once inside, the permeant moves back and forth between $M_1$ and $M_2$ many times. It visits $M_2$ about $f_1/b_2$ times as often as $M_1$, and leaves through $A$ or $B$ in the ratio $b_1 : (f_1/b_2)\,f_2$. With symmetry that ratio is 1 : 1.

**No central barrier, Method 2.** Nearly every successful path has $m \ge 1$, and Method 2 discards all of them.

### 5.4 Lowering the central barrier

Lowering the barrier between $M_1$ and $M_2$ raises $f_1$ and $b_2$ together; in a symmetric bilayer they are equal. The table below fixes $P_B = 10^{-4}$ and varies $x = P_M/P_B$:

| $x = P_M/P_B$ | 0.01 | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|---|
| Method 1, $P_\text{transit}/a$ | 0.0098 | 0.0833 | 0.333 | 0.476 | 0.498 |
| Method 2, $P_\text{wobble}/a$ | 0.0098 | 0.0826 | 0.250 | 0.083 | 0.0098 |

- **Method 1** rises steadily and levels off at $a/2$.
- **Method 2** peaks at $a/4$ when $x = 1$ and then falls. For $P_B \ll 1$ it is $a\,x/(1+x)^2$, which takes the same value at $x$ and $1/x$. So Method 2 cannot tell a centre 100× harder to cross than the head groups from one 100× easier.

### 5.5 Dependence on staging

Under (M) the true transit probability is a physical quantity. It cannot depend on where the bookkeeping milestones are placed, as long as memory loss holds at each of them.

- **Method 1** is exact under (M), so it inherits this property.
- **Method 2** does not. Its $N$-stage form is $a\prod_{i=1}^{N-1} f_i/S_i$, which drops the returns at every internal milestone. Each added milestone in a region the permeant crosses easily adds a junction with large $r$, and lowers the result.

Section 6.2 shows this on an exactly Markovian random walk. Adding two milestones inside the membrane leaves Method 1 unchanged and lowers Method 2 by a factor of 10 to 2000.

### 5.6 Why Method 1 is the more generally applicable one

1. **No extra approximation.** Both methods share (M). Method 2 adds a second assumption, no returns, which holds only in one regime: $f_1 \ll b_1$ or $b_2 \ll f_2$.
2. **Correct in every regime.** Method 1 gives the right limits and the right trend for any profile: central barrier, no barrier, or interfacial wells. Method 2 has the wrong trend once the centre is easier to cross than the head groups, and goes to zero in the barrier-free limit.
3. **Independent of staging, any number of stages.** Method 1 extends exactly to $N$ stages through the PPTIS recursion, and its result does not depend on milestone placement. Method 2's error grows with every added junction.
4. **Works for asymmetric bilayers.** Given measured $b_1$ and $b_2$, Method 1 stays exact. Method 2 then requires its condition to hold separately at both milestones.
5. **Nothing to gain from Method 2.** Checking that Method 2 is safe means computing $r$, which needs the same five numbers as Method 1. Once they are known, Method 1 costs nothing extra.

Method 2 remains useful as an interpretation. $1 - r = P_\text{wobble}/P_\text{transit}$ is the fraction of transits that cross the centre only once in the milestone sense, with no return from $M_2$ to $M_1$.

---

## 6. Numbers

### 6.1 The proline runs

The stage probabilities below are the last row, column 3, of each stage's `Pcross.txt`. Pro-yne values are from `wham/` (February 2026); free proline values are from `wham_1000/`. The symmetric forms (10) and (12) are used.

| run | $P_A$ | $P_M$ | $P_B$ | $r$ | returns per success | $P_\text{transit}$ (M1) | $P_\text{wobble}$ (M2) | M2 / M1 |
|---|---|---|---|---|---|---|---|---|
| L Pro-yne | 6.51e-3 | 2.90e-5 | 7.07e-6 | 0.65 | 1.8 | 2.90e-3 | 1.02e-3 | 0.35 |
| D Pro-yne | 3.36e-3 | 4.01e-5 | 3.52e-5 | 0.28 | 0.40 | 1.17e-3 | 8.36e-4 | 0.72 |
| L Pro | 3.12e-3 | 3.85e-6 | 2.83e-4 | 2e-4 | 2e-4 | 4.136e-5 | 4.136e-5 | 0.9998 |
| D Pro | 2.62e-3 | 2.50e-6 | 2.49e-4 | 1e-4 | 1e-4 | 2.581e-5 | 2.581e-5 | 0.9999 |

- **Free proline** has a central barrier ($P_M \ll P_B$), so both methods give the same permeability: 0.309 cm/s for L and 0.102 cm/s for D.
- **Pro-yne** has no central barrier. With the notebook prefactors (2842 and 7746 cm/s), Method 2 would give 2.9 instead of 8.2 cm/s for L, and 6.5 instead of 9.0 cm/s for D. It would also halve the L/D ratio of $P_\text{transit}$, from 2.5 to 1.2.

The Pro-yne stage probabilities themselves are noisy, with WHAM relative errors of up to about ×4. The ratio M2/M1 depends only on $r$, so it says which formula to use regardless of that noise.

### 6.2 Checks

**Monte Carlo of the chain.** $4\times10^5$ walkers were run through the chain of Section 1.6, for five random sets of $(f_1, f_2, b_1, b_2)$ between 0.05 and 0.9 with no symmetry imposed.
- Equation (9), the Monte Carlo and `transit_probability` agree to 3 to 4 decimals.
- Equation (11) agrees with the Monte Carlo fraction of successes that never return from $M_2$ to $M_1$.

For $P_M = 0.5$, $P_B = 0.2$ (so $r = 4/9$), the probability of success with exactly $m$ returns is:

| $m$ | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Monte Carlo | 0.2782 | 0.1237 | 0.0551 | 0.0242 |
| $P_\text{wobble}\,r^m$ | 0.2778 | 0.1235 | 0.0549 | 0.0244 |

**Exactly Markovian random walk, two stagings.** The test system is:
- a one-dimensional walk on 81 sites with Metropolis hops, so memory loss holds exactly at every milestone;
- milestones placed between sites, at 10.5, 25.5, 54.5 and 69.5 (3 stages), plus 34.5 and 45.5 for 5 stages;
- head-group barriers of 5 kT at sites 18 and 62, and either a 2 kT well between sites 22 and 58 or a 7 kT central barrier at site 40.

| profile | exact | Method 1, 3 stages | Method 1, 5 stages | Method 2, 3 stages | Method 2, 5 stages |
|---|---|---|---|---|---|
| no central barrier | 9.379e-4 | 9.379e-4 | 9.379e-4 | 1.39e-5 | 1.27e-6 |
| central barrier | 2.238e-4 | 2.238e-4 | 2.238e-4 | 2.197e-4 | 1.10e-7 |

Method 1 reproduces the exact result for both stagings. Method 2 is close only for the central barrier with three stages. With five stages it is 2000× too low even there, because the extra milestones sit in flat regions where returns are common.

---

## 7. Other expressions you may come across

- **The old code and notebook formula**, $P_A P_M P_B/(1 - P_M P_B)$. It treats every failed excursion as a return to the water. It is too small by about $P_B(P_B + 2P_M)$: seven orders of magnitude for free proline and eight to nine for Pro-yne.
- **Vervust et al., Biophys. J. 122, 2960 (2023), SI Eq. 6**, $P_\text{entr}\,k_\text{int}/(k_\text{esc} + 2k_\text{int})$, where $k$ is a flux times a crossing probability. When the two fluxes are equal it equals (10), except for the factor $(1 - P_B)$, which changes the proline result by about $10^{-5}$. Here the fluxes are equal in principle: the internal stage's $\lambda_A$ and the mirrored escape stage's $\lambda_A$ are the same interface.

## 8. Limits shared by both methods

- **Memory loss at $M_1$ and $M_2$.** If the outcome of an excursion depends on the history, for example through slow lipid rearrangement or permeant orientation that persists across the milestone, neither formula holds. Milestones belong where the permeant lingers long enough to forget how it arrived, such as the interfacial wells near ±14 Å.
- **The three or five inputs carry the statistical errors of the RETIS stages.** The formula choice does not reduce them.
