# Geometric Cognition: Flow Fields, Goals, and Changes of Representation

Geometric Cognition project · working theory paper · draft 11

## Abstract

Problem difficulty depends on how a task is represented and which operations the solver can perform. We model goal-directed activity as trajectories with explicit transitions and costs. In a finite model with partial information, we characterize the number of instructions required for a system to achieve a goal by a deadline and bound how that cost changes when its repertoire of feedback rules is replaced. Worked systems show how interventions can distinguish different goals or reveal distinctions lost by an abstraction. We then formalize what must be preserved when a solver extracts a problem from language and changes its representation. The main hypothesis is that a solver can learn to choose or construct transformations that repay their cost on unseen problems. We give criteria for testing this hypothesis and propose experiments in AI and tutoring.

**Scope.** Sections 1–12 develop the mathematical models, finite examples, and a retrospective TAME case study. Sections 13–16 connect those results to problem formulation, changes of representation, and transfer between spaces. The finite results hold under the stated assumptions. The proposed learning mechanism and tutoring advantage remain to be tested.

## 1. From distinctions to dynamics

Choose a boundary, a finite nonempty set X of external situations, and a goal predicate G on histories. A situation can include a requested target. The sender sees x. The system sees only its permitted observations. Hidden initial conditions and disturbances range over a nonempty set U(x). Fix the clock, action costs, memory, network, internal traffic budget and allowed external interface before comparing systems.

At node i let zᵢ be memory and Wᵢ a predictive model. One possible deterministic realization is

    oᵢ(t) = Oᵢ(s(t))
    (aᵢ(t), mᵢ(t), zᵢ(t+1)) = pᵢ(Wᵢ, zᵢ(t), oᵢ(t), incomingᵢ(t))
    incomingᵢ(t+1) = messages routed to i along E at t
    s(t+1) = F(s(t), a(t), disturbance(t)).

A public instruction selects p from a finite preinstalled menu P before the run. No further external advice is available. A single p may branch locally throughout execution. W can be explicitly predictive, for example a map from memory and candidate action to predicted next observation. Record how p uses it. An arbitrary controller need not contain a world model.

The distinctions available to a node partition histories by what it can currently tell apart. Histories in one cell force the same response for fixed p. Relations between cells are induced by transitions. This is a minimal operational interpretation of the distinctions-and-relations idea. A partition alone need not support deterministic dynamics.

On the joint state including queues, memory, clock and any goal monitor, closing the loop gives a map Φₚ for each disturbance. In vector coordinates its discrete flow is Φₚ(q) − q. On symbolic states use directed edges. A coordinate change can alter arrow lengths while preserving every success event. Specify a metric separately before making geometric claims.

## 2. One object for geometry and information

Let τₚ(x,u) be first acceptance time, infinity on failure. For maintenance goals use a monitor that accepts only after the required interval. Define the robust time matrix

    D(x,p) = max over u in U(x) of τₚ(x,u)
    Sₚ(t) = {x : D(x,p) ≤ t}.

Use finite uncertainty sets here. For a stochastic extension replace the time by the first deadline at which the minimum acceptance probability across hidden configurations reaches 1−ε. Hold ε fixed.

Each column is a feedback rule's basin of success at each deadline. Each row records the rules that can solve a situation. This matrix forgets trajectory shape and mechanism. Keep the underlying flows for causal analysis.

For nonempty Y ⊆ X let K(Y,t) be the fewest columns whose basins cover Y, infinity if impossible. Then

    C(Y,t) = ⌈log₂ K(Y,t)⌉
    H(Y,b) = min over Q ⊆ P, 1 ≤ |Q| ≤ 2ᵇ of max over x in Y of min over p in Q of D(x,p).

**Proof.** A b-bit code exposes at most 2ᵇ columns. The informed sender chooses the fastest exposed column for each row. Conversely index any such menu with b bits. Thus H(Y,b) ≤ t exactly when C(Y,t) ≤ b. This assumes fixed-length messages and free installation. A fixed spontaneous response p₀ has its own time maxₓ D(x,p₀).

With full state information let d be shortest legal unit-action distance to acceptance, including monitor state and using the same physical moves. For each realized path its length is at least d from its start, allowing an optimistic graph over disturbances. Consequently

    max over x,u of d(q₀(x,u)) ≤ H(Y,unlimited) ≤ H(Y,0),

where x ranges over Y. The first gap can reflect hidden information or restricted actions in the menu. The second measures the time price of sharing one rule. Neither gap alone identifies intelligence.

For a static graph and finite distances, the sum along a successful path of 1 + d(q_next) − d(q) equals path length minus initial distance by telescoping. Every term is nonnegative. A temporary increase in an observer's error score can occur with zero excess length. Test delayed gratification against the system's legal moves and identify the score being sacrificed.

## 3. Exact comparison across systems

Fix a goal and common X. Compare A at deadline t with B at deadline s. Their internals can differ. Assume A solves at least one situation. Define

    r = max over p with nonempty Sᴬₚ(t) of K_B(Sᴬₚ(t),s).

**Theorem.** Over all nonempty Y with finite K_A(Y,t),

    max_Y K_B(Y,s) / K_A(Y,t) = r
    max_Y [C_B(Y,s) − C_A(Y,t)] = ⌈log₂ r⌉.

**Proof.** Replace each column of an optimal A cover by at most r columns of B. This gives the upper bound on counts. Round logs using ⌈a+b⌉ ≤ ⌈a⌉+⌈b⌉. For equality choose Y equal to the maximizing A basin. A needs exactly one column there. The same witness proves infinite loss if a situation becomes unreachable. ∎

This sharpens the replacement bound in [the communication derivation](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/proofs/Communication.md). The worst loss always has a witness that A handles without advice. The maximizing subset can be atypical. Report the original test family alongside it.

**Composition.** At aligned intermediate deadlines r(A,C) ≤ r(A,B) r(B,C) by replacing twice when the factors are finite. A hierarchy of verified replacements therefore has additive upper bounds in bits. Each replacement must be valid at the actual interface. Isolated component scores do not guarantee compatibility of simultaneous messages, timing or shared resources.

**Learning criterion.** B preserves or improves A's instruction cost on every subset exactly when every nonempty old basin fits inside some new basin. This follows by setting r = 1. Equal whole-family cost can hide forgetting. On three situations let A's basins be {1,2}, {3} and B's be {1}, {2,3}. Each needs one bit overall. On {1,2} B loses a bit, and on {2,3} it gains one.

For repeated independent tasks with coordinatewise execution, replace K by the fractional cover number κ and use log₂ κ as the limiting bits per task. The same sharp ratio holds with fractional counts. Multiply each old fractional weight by the weights of its replacement cover and sum. Each nonempty old basin has old fractional cost one, giving equality. See [the block proof](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/proofs/Communication.md#independent-repetitions-with-coordinatewise-execution) for the coding assumptions.

## 4. A worked flow with an exact time price

A target is one of n marked sites. A mobile sensor starts at a hub and can inspect one site per tick, moving directly between sites. It observes only hit or miss and stops on a hit. All deterministic search orders are available. The sender knows the target.

Before the first hit, all observations are misses. Following this branch for t ticks lists at most t distinct sites, so one rule covers at most t targets. Partition the targets into groups of size at most t and search each group in order. For t ≥ 1,

    K(X,t) = ⌈n/t⌉,     H(X,b) = ⌈n/2ᵇ⌉.

Full-information distance is one for every target. The time price comes entirely from unresolved distinctions. If a learned cue reliably identifies a group of possible sites, a rule can use a different order per group. For largest group size m the exact formulas replace n by m. Necessity holds on that group. For sufficiency reuse each instruction index across groups. A cue encoding only an independent nuisance leaves the bound unchanged under worst-case nuisance values.

This supplies a falsifiable mechanism. For eight sites and two inspections, four equally sized reliable cue groups eliminate both external bits. Four nuisance labels eliminate neither. The cue is an information resource. Charge its acquisition and training separately. With noisy cues the partition proof may fail.

## 5. Scale, agency and experiments

A group can be treated as a node by retaining its joint state and boundary ports. For a smaller deterministic description π, require equal projected states to produce equal boundary outputs and equal next projected states under each common input and corresponding controller. Require acceptance to agree too. Induction then preserves every output trace and hitting time. With matching initial conditions, uncertainty and controllers in both directions, D and all costs agree up to duplicate columns. This gives a sufficient test for abstraction. Many boundaries can pass it.

For candidate goals define the resource-dependent light cone as those G with H_G(X,b) ≤ t. If one installed system must handle multiple requested goals, include the goal in x and solve the joint task. Separate zero-bit designs for each goal need not yield one zero-bit generalist.

To test autonomous regulation, freeze the default controller, perturb the regulated variable, vary the route back and intervene on a candidate internal target. Predict the recovered value on held-out interventions. Compare with passive relaxation and fixed stimulus-response models. Identical trajectories under all available interventions leave goal attribution unresolved.

To test collective competence, compare optional links with disconnected controls under matched local sensing, clocks and actuators. Optional links preserve old basins by silence. For two nodes privately observing one bit each and both required to output parity, disconnected nodes need one broadcast bit. Holding one local input fixed proves necessity. Exchanging the two local bits in one simultaneous round suffices without guidance if the deadline permits delivery. Record those two internal bits.

For learning, write W′ = L(W, experience) and freeze both versions for evaluation. Choose an independent measure of relational integration, such as an RCD measure described in the [TAME study](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/PAPER.md). Compare goal-relevant coupling with equally active nuisance coupling, recording default recovery, both directed replacement costs and internal traffic. A rise in measured integration with unchanged guidance under nuisance coupling would challenge an unconditional integration claim. No learning law or implication about integration follows from the theorem.

First sorting experiment. Enumerate small arrays, legal moves and actual local controller options. Log shortest distance, observer score and acceptance time separately. Compare the original five-input example with all six permutations. Adding 321 makes two steps impossible even with unlimited advice, since each adjacent swap removes at most one of its three inversions. This checks whether a reported communication advantage survives a change in the disturbance family.

## 6. Inferring a goal from a flow

Start with the default controller and no instructions. Separate three claims.

1. **Regulation.** An output recovers after displacement, and disrupting a particular feedback path weakens recovery.
2. **An internal reference.** Changing a candidate internal state changes which output is restored, with the plant and sensing held fixed.
3. **Endogenous selection.** During ordinary operation an internal process sets that reference. Test how the reference is generated inside the proposed boundary.

A fixed thermostat can satisfy the first claim. A programmable thermostat can satisfy the second even if a person supplies every setting. These are grades of causal evidence. They do not establish subjective awareness.

### 6.1 Identical flows under ordinary observation

Let y be integer temperature in arbitrary units, b an offset added only to the sensor reading, r a candidate register, and c either 1 for an intact actuator or 0 for a cut. Add the given increment to y each tick. Take sign(0) = 0.

| Mechanism | Increment | Restored value when intact |
|---|---|---|
| Passive relaxation | sign(3 − y) | 3 |
| Fixed feedback | c sign(3 − y − b) | 3 − b |
| Variable reference | c sign(r − y − b) | r − b |

At r = 3, b = 0, c = 1 the maps coincide pointwise. Induction gives identical trajectories for every starting temperature, even under identical sequences of external displacements. No amount of baseline trajectory data can distinguish these mechanisms.

At r = 4 and b = −1 the respective endpoints are 3, 4 and 5. One combined intervention separates these three candidates. To identify individual effects, vary r and b independently. Cutting the actuator leaves only the passive model recovering from displacement. These predictions require a selective cut and a sensor offset that does not also change the plant.

A one-unit upward reference shift cancels a one-unit upward sensor bias exactly in the variable model, at every step. This predicts an entire held-out trajectory. Other implementations computing the same difference remain indistinguishable.

### 6.2 Which distinctions can the investigator recover?

Fix a finite hypothesis family M, a label g(h) of interest, and a library of resettable experiments. Write R(h,e) for the deterministic observation from experiment e. A fixed panel Q identifies the label exactly if and only if

    for every h,k with g(h) ≠ g(k), some e in Q has R(h,e) ≠ R(k,e).

Equal records force the same decoded answer. Conversely, return the common label of the hypotheses consistent with the record. Thus minimum panel size is a set cover on pairs with different labels. If a pair survives the entire library the label cannot be identified there.

In control, policies cover situations. In inference, experiments cover disagreements. The investigator must run the panel, so its size counts experiments directly, without a logarithm.

### 6.3 Exact cost of reading a target from local arrows

Assume the feedback law is known to be sign(r − y), with r one of m consecutive integers. A probe sets y to a candidate integer and reads one increment. The reference is stable across resets. No final equilibrium is observed.

**Proposition.** For m ≥ 1, optimal worst-case probe counts are

    predetermined probes = floor(m/2)
    adaptive probes      = floor(log₂ m).

For k predetermined probes, sorted probe locations divide the line into at most k singleton equalities and k+1 intervening regions. All targets in the same region give the same record. Hence m ≤ 2k+1. Probing the second, fourth and subsequent even-ranked targets attains the bound.

For adaptive probing let N(d) be the largest identifiable family with d probes. With zero probes N(0) = 1. Equality resolves one candidate. The two strict branches can each accommodate N(d−1) candidates, attained by a median split. Thus N(d) = 2N(d−1)+1 = 2^(d+1)−1, giving the stated inverse. ∎

With targets 1 through 7, first probe 4. If the arrow points down, probe 2. If it points up, probe 6. Equality ends the search immediately. Two adaptive probes suffice, while a fixed panel needs three. The device itself needs zero external instructional bits to reach its stored target given enough time. If the investigator can wait for equilibrium, one run suffices instead. Observation duration belongs in the protocol.

### 6.4 Where did the target come from?

Suppose an internal memory bit a and an external command bit b always agree in ordinary operation. Compare r = 2 + 2a with r = 2 + 2b. Even perfect recovery of r leaves its source unresolved. Hold b fixed and flip a independently. At y = 3 the predictions point in opposite directions when a ≠ b. This identifies which bit drives the comparator within this family. A memory bit may itself be a copy of yesterday's command.

A stronger experiment starts replicas from matched memory and holds the command history fixed. Vary an internal condition upstream of the proposed selector. Test whether the reference changes before the output moves, whether fixing the reference blocks the output change, and whether replaying that reference restores the predicted behavior. Repeat under a new disturbance. These tests support internal mediation under the stated causal model. A hidden command or an intervention with a direct plant effect can invalidate the inference.

### 6.5 Returning to the time matrix

Infer a candidate reference map ρ from calibration experiments. Freeze it before testing. For trial x with pre-disturbance memory z₀, set the evaluation target to ρ(z₀). Require the output to return within tolerance for a specified dwell time. Keep this target fixed even if a policy rewrites its register. Otherwise a policy could score instant success by setting its target equal to its current output.

From y = 1 with stored target 4, the intact unit-step controller first reaches 4 after three ticks. Rewriting the register to 1 and holding still fails the frozen-target test forever. For legitimate retargeting, specify the selector and allowed triggers before testing. Score selection and execution separately.

If several targets survive calibration, carry that ambiguity into U(x) and report hypothesis-specific and robust costs. An infinite robust cost can reflect the investigator's uncertainty.

Fit competing models on single interventions and predict paired cancellations, actuator cuts and recovery times on withheld trials. Reject the proposed comparator if those predictions fail under verified manipulations. The scalar proof assumes an ordered output and a known feedback family. Cycles, maintained ranges and distributed goals require richer hypotheses.

## 7. When does a collective regulate something its parts do not?

Two units contribute amounts x₁ and x₂ to a total Y. Each stores only its own reference rᵢ and reports its own error eᵢ = rᵢ − xᵢ. Each receives the other's error. A functioning actuator updates by

    Δxᵢ = (eᵢ + λ eⱼ)/(1 + λ),     0 ≤ λ ≤ 1.

A clamped actuator makes no change but keeps sensing and reporting. Assume synchronous updates, real outputs and no saturation. λ is a fixed coupling parameter within each trial. No register stores R = r₁ + r₂. Each unit can compute the global error at λ = 1. Distributed storage of the target is compatible with locally accessible error.

### 7.1 What becomes collective?

With both actuators intact, adding the updates gives Y′ = R for every λ. Total recovery alone cannot detect the coupling. Subtracting gives

    (e₁′ − e₂′) = [2λ/(1 + λ)] (e₁ − e₂).

For λ < 1 both local errors converge to zero. At λ = 1 the difference persists indefinitely. Every allocation with the correct total is stationary. The flow corrects displacements perpendicular to that line and leaves displacements along it untouched. This is an exact change in what the system restores. Near λ = 1 slow local recovery can mimic indifference over a short observation window.

Consider r = (3,7). At full coupling both (3,7) and (6,4) are stable. An isolated pair at λ = 0 immediately undoes the redistribution. The collective tolerates a local error of three in each unit because the errors cancel.

### 7.2 A discriminating intervention

Hold x₂ at c and leave its sensor live. The first unit converges to

    x₁* = r₁ + λ(r₂ − c),     R − Y* = (1 − λ)(r₂ − c).

Indeed its distance from x₁* is multiplied by λ/(1 + λ) each tick. Thus only full coupling gives exact compensation for every clamp. With r = (3,7) and c = 4, unit 1 moves toward 6, away from its own reference of 3. Silencing the remote error by replacing it with zero abolishes compensation. Replaying the correct error restores it. A disabled sensor and a disabled actuator are different interventions.

At full coupling, for n units each receiving the mean of all n errors, k functioning actuators give

    R − Y′ = (1 − k/n)(R − Y).

This follows by summing k equal increments. Any positive k suffices for convergence if the others remain fixed and all sensors work. For 0 < k < n and initial absolute error E > ε > 0, the time matrix entry for this policy is ⌈log(ε/E) / log(1 − k/n)⌉. With all actuators active it is one tick. With none it is infinite. Under saturation the remaining units must have sufficient range.

### 7.3 Information and the candidate boundary

Keep the second output clamped at a known c. Let r₂ range over m possible values, with identical local initial conditions at unit 1. Remove the remote link and all other cues. For exact terminal success each deterministic instruction produces one terminal output, while m distinct outputs are required. Hence at least ⌈log₂ m⌉ external bits are necessary, sufficient if the menu can set each required value. With the link, a single policy can set x₁′ = x₁ + e₁ + e₂ in one tick under the known clamp. This last policy uses gain one, distinct from the averaging law above. Internal transmission still costs information.

The pair is a candidate regulatory unit for the total under these interventions. Enlarging the boundary includes the missing information path. This argument does not select a unique boundary for every goal.

### 7.4 What emerged, and what remains supplied?

The sum exists at every coupling. What arises at full coupling is a family of interchangeable allocations together with exact compensation for a disabled contributor. The local references and mixing law were supplied. The system has acquired a collective way of defending a target whose numerical value is inherited.

There is a useful constraint on proposed learning laws. If references change only by pairwise transfers, Δr₁ = −Δr₂, then ΔR = 0. Even dramatic internal reorganization cannot select a new total through this mechanism. At full coupling such transfers leave the entire output flow unchanged for fixed initial outputs. A changing total requires a nonzero net reference update or a change in how local states determine the target.

To test target formation, keep the output law fixed, manipulate an upstream internal condition, and estimate the restored total after the condition is removed. Independently check that the new total survives redistribution and actuator clamps. Compare against a fixed target with altered recovery speed. Persistent shifts could also come from sensor drift, so measure sensor offsets separately. This separates formation of a reference from execution of a shared correction.

Run [`emergence_check.py`](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/collective_regulation/emergence_check.py) for exact rational checks of the full-coupling law and clamp examples.

## 8. A collective that selects and defends a new reference

Section 7 supplied a fixed total of 10. Can the same two components settle on different totals after a transient fluctuation, with no continuing instruction? Give each unit a memory zᵢ that shifts its reference. Keep the selection dynamics separate from execution so we can intervene on each.

    r₁ = 3 + z₁,   r₂ = 7 + z₂,   m = (z₁ + z₂)/2
    f(v) = v/(1 + |v|)
    zᵢ′ = zᵢ/2 + g f(m),     0 ≤ g ≤ 1
    xᵢ′ = xᵢ + [(r₁ − x₁) + (r₂ − x₂)]/2

Each unit adds its own and its neighbor's memory signals with fixed weights 1/2. Cutting the selector link replaces the neighbor signal with zero, preserving the weights and the separate error link. Updates are synchronous. The output total Y = x₁ + x₂ therefore satisfies Y′ = 10 + 2m. Neither output drives the selector. This deliberate separation makes the model testable.

### 8.1 Exact selection threshold

**Theorem.** For g ≤ 1/2 every initial memory converges to zero. For g > 1/2 and m₀ ≠ 0,

    z₁,z₂ → sign(m₀)(2g − 1)
    Y → 10 + 2 sign(m₀)(2g − 1).

At exact cancellation m₀ = 0 the total stays at 10 after the first update. With the selector link cut, both memories decay to zero for every allowed g.

**Proof.** The difference z₁ − z₂ halves each step. The mean evolves independently by m′ = m/2 + g f(m), an odd strictly increasing map preserving sign. For u = |m|,

    u′ − u = u(2g − 1 − u) / [2(1 + u)].

For g ≤ 1/2 every positive magnitude decreases to zero by continuity. Above threshold the positive fixed point is a = 2g − 1. The increment points toward a and monotonicity prevents overshoot. Every positive magnitude therefore converges to a. With the link cut each magnitude evolves by u′ = u/2 + g u/(2 + u), strictly below u for u > 0. Its only fixed point is zero. ∎

At g = 3/4 the stable totals are 9 and 11. No component in isolation sustains either shift. The two branches are related by reversing both memory signs. Exact symmetry stays exact in this deterministic model. A fluctuation supplies the sign, and positive feedback amplifies it. If the investigator chooses that sign deliberately, count it as an external instruction.

### 8.2 A falsifiable distinction between moving and retargeting

Prepare the upper branch z = (1/2,1/2). Remove all selection inputs. The following are predictions for ideal interventions.

- **Displace the output.** Set Y to 9 without touching memory. The next total is 11. Conversely displacing the lower branch to 11 restores 9. The same observable output can have opposite subsequent behavior depending on hidden memory.
- **Perturb one memory.** Subtract δ from z₁ once. The new mean is (1 − δ)/2. For 0 ≤ δ < 1 the old target returns. At δ = 1 the mean stays zero. For δ > 1 the system switches to 9 and defends it after the pulse ends.
- **Remove only selector communication.** The target drifts back to 10 even though the output feedback still works. Cutting only the actuators instead preserves the selected memory while preventing correction.
- **Clamp one contribution.** With settled memory and one functioning actuator, the total error halves each tick by section 7. Which total is restored depends on the selected branch.

These tests separate memory from execution within this architecture. An ordinary bistable output can also resist small disturbances. The stronger test is to hold the entire output vector identical while swapping only the selector state, then predict recovery and repeat under a clamp. Alternative hidden mechanisms with identical intervention records remain possible.

### 8.3 When is this a new goal?

The sum of the original references is the same in both histories. The coupling creates two stable reference values unavailable to isolated units. The equations supply the possible branches and the feedback law. The history selects which branch persists. This establishes collective selection in a designed family. It does not explain why either branch is useful, demonstrate invention of a new objective variable, or show that the system can revise its own selection law.

There is also a distinction between storing a choice and needing guidance. At the settled branches, the sign of either local memory reveals the choice. The choice requires coupling to persist here even though it can be read locally. Under equally probable branches it carries one bit. An intact controller needs no external bits to restore its own selected target. If both memories are erased and all remaining observations are identical, a deterministic receiver asked to recover the former target at a fixed deadline needs at least one bit from an informed sender. One bit suffices if the menu can reinstall either branch. This is the section 3 cover argument on two histories. Freeze the pre-erasure target when scoring.

A next test of adaptive selection would introduce contexts in which opposite branches improve an independently measured outcome. Compare branch choice to a symmetric random seed and to a fixed bias, then reverse the context mapping. The present selector has no access to context and predicts no advantage over chance for balanced contexts independent of initialization.

Run [`selection_check.py`](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/goal_selection/selection_check.py) for exact mode identities, numerical convergence, output recovery and clamp checks.

## 9. Iterated dynamics space — promoting motifs and rewrites

A pattern becomes a useful higher-level state when it tells us enough to predict what the allowed rewrites will do next. A count of motif occurrences may fail this test. We can construct the smallest additional distinctions needed to repair it, given a specified observation and intervention interface.

### 9.1 The promotion operation

Let X be a finite configuration space, A a finite alphabet of named deterministic rewrites Fₐ on X, and h an observation. For a graph, h might return a graph of motif occurrences, retaining their types, multiplicities and overlap relations. A single occurrence can be a vertex in this graph. A whole observed configuration is a point of the proposed higher space. These two senses of “point” must be distinguished when motifs coexist. For a moving pattern, include the necessary history window or monitor in X. Encode unavailable operations with an observable failure state if availability matters.

For a word w apply rewrites in written order. Define

    x ≡ y  iff  h(F_w(x)) = h(F_w(y)) for every finite w, including the empty word.
    M = X/≡,     π(x) = [x],     F̄ₐ([x]) = [Fₐ(x)].

Call the resulting observed transition system Promote(X,A,h). The higher state is the motif description plus just enough context to predict its future observations. Named rewrites remain available at the new level.

**Theorem.** This is the coarsest deterministic description preserving h and closed under every allowed rewrite. For well-definedness, prefix any future word by a. Equivalent inputs then have equivalent successors. Conversely, if a description q determines h and its own next state under every a, then q(x) = q(y) implies agreement on every word by induction. Thus q refines π. This is standard deterministic state minimization applied to motif observations. Minimality is relative to h and A. It supplies no canonical choice of motifs.

**Construction.** Start with color c₀(x) = h(x). At each round assign equal colors to identical signatures

    cₖ₊₁(x) = (cₖ(x), (cₖ(Fₐ(x))) for a in A).

By induction equality at round k means agreement through length k. Each strict round increases the number of classes, so there are at most |X| − |h(X)| strict rounds. Once stable, every color has a unique successor color for each rewrite. A split at round k gives a shortest distinguishing experiment of length k for that pair. If all configurations separate, this interface admits no exact compression.

### 9.2 Six sites and a two-step distinction

On a ring of six bits observe the number of ones. E keeps a one only when both neighbors are also one, updating simultaneously. C complements every bit.

    000011  → C →  111100  → E →  011000
    000101  → C →  111010  → E →  010000

Both begin with two ones. E alone gives zero in both, and C alone gives four in both. The two-step experiment gives two versus one. The preserved distinction concerns how the zeros are arranged before they become active.

Across all 64 labeled rings, counts give 7 classes. One-step prediction requires 10 and two-step prediction requires 12. No further split occurs. These 12 states predict counts for arbitrary sequences, including adaptive choices based on past counts. They need not reconstruct the ring.

### 9.3 Iteration across scale

On those 12 states, retain only whether any site is active as the next observation. Keep E and C. Refinement yields 10 states. If only E is available it yields 5, corresponding to extinction after zero, one, two or three ticks, or persistence forever. Repeating promotion with unchanged observations and rewrites on a minimal system gives no further compression.

**Composition.** If a second observation factors through π and its actions are fixed words of first-level rewrites, promoting in stages gives the same partition on X as promoting directly with those words and the second observation. Indeed π commutes with each rewrite, hence with every concatenation of words. Both tests therefore compare exactly the same observed histories. New interventions outside that interface require a fresh closure test.

### 9.4 Iteration across dynamical order

Take a library P of rules admitting well-defined actions on M. Observe each rule by the entire transformation it induces on M. Let B be edits Uᵦ of rules. Now apply the same construction to P with B as its alphabet. A point in this space represents a rule together with the distinctions required to predict the effects of future edits. This can be repeated on edits themselves.

On the ring, identity and rotation induce identical transformations of the 12 classes because rotation preserves counts and commutes with both rewrites. Consider a toy edit that replaces rotation by complement and leaves identity and complement unchanged. The two previously indistinguishable rules separate after this edit. Three rules give two immediate effects but three edit-sensitive classes. The edit must have access to the implementation for this example to apply. If it sees only the current induced map, it cannot perform that distinction.

Scale groups configurations. Order makes transformations themselves the objects transformed. Neither operation implies the other. For joint execution, a promoted rule class determines its action on M, and a promoted edit determines the next rule class. If edit selection depends on hidden configuration details, refine the joint state (x,p) instead.

### 9.5 Revisiting the collective selector

In section 8, the mean m predicts its own evolution under intact coupling for every g. The mean alone fails when the selector link can be cut. At g = 3/4 the memories (2,0) and (1,1) both have mean 1. After one cut update their means are 11/16 and 3/4. The output totals one tick later are 11.375 and 11.5. Thus an intervention at the lower level exposes a distinction invisible in the intact flow.

For these two symmetric updates, retaining the mean and absolute difference suffices. They reconstruct the unordered memory pair, and both updates commute with exchange. A named intervention on unit 1 can require the ordering again. The real-valued example uses the closure test, without claiming finite termination.

### 9.6 From prediction to agency

If acceptance is observable through h, equivalent states have identical hitting times for every rewrite word. Feedback policies reading only h with identical initial controller memory choose the same actions by induction. Thus section 2's time matrix and guidance costs survive promotion under the same policies, uncertainty cases, clocks and action costs. A macro action bundling several ticks must preserve intermediate acceptance and elapsed time for this conclusion.

Prediction alone is insufficient evidence of agency. A passive ring passes the closure test. Test recovery, compensation and reference interventions separately. The open modeling problem is how a system discovers which observations and interventions matter. The construction tests a proposed interface and supplies counterexamples when it fails.

Run [`motifs_check.py`](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/iterated_dynamics/motifs_check.py) to reproduce the ring partitions, both composition checks, the rule edit and the selector counterexample.

## 10. When does abstraction preserve the dynamics of rules?

A four-channel device routes four unit inputs to four outputs by a hidden permutation. Observe only the total delivered. All 24 wirings deliver four. Now remove a named connection, if present. The total falls to three exactly when that connection belonged to the wiring. The possibility of a future edit makes a previously invisible distinction predictive.

### 10.1 Giving the two orders a common meaning

Section 9 promotes configurations and also promotes rules. These operations have different domains, so writing their difference directly is undefined. Compare two ways of predicting the same experiment instead. Fix a finite implementation library P closed under named edits U_b, and let q(p) be the present observable behavior of p. It may be the transformation induced on a fixed configuration quotient, or the full output table on a specified test interface. Include all reachable edited implementations. If an implementation lacks a well-defined action on the configuration quotient, repair that quotient first.

1. Abstract first. Keep q(p) and try to apply each edit directly to that description.
2. Edit first. Apply the edit to p and then observe q(U_b(p)).

**Descent theorem.** The two orders agree for every word of edits exactly when, for every b,

    q(p) = q(r)  implies  q(U_b(p)) = q(U_b(r)).

Necessity follows because a deterministic edit on one description has one result. For sufficiency define V_b(q(p)) = q(U_b(p)). The implication makes this independent of the representative and unique on q(P). Induction gives V_w ∘ q = q ∘ U_w for every edit word w. When the implication fails, the abstract edit is ambiguous. A numerical difference between two maps would require choosing an extra approximation.

### 10.2 How much information repairs the failure?

Define p ≈ r when q(U_w(p)) = q(U_w(r)) for all finite words, including the empty word. This is section 9's refinement on implementations. For an allowed starting set I ⊆ P, let d(y) count distinct ≈ classes intersecting I with present observation y. Compute equivalence over all reachable states before restricting to I.

**Exact repair cost**

    B(I) = ⌈log₂ max over y in q(I) of d(y)⌉.

An informed encoder sees p once. The predictor already knows y, receives a fixed-length message before any edits are chosen, and must predict the observed behavior after every edit sequence. Both know the library and may store the prediction table without charge. Two inequivalent implementations sharing y require different messages because a distinguishing word exists. Conversely index the class within y, then update that class using the induced edits. This proves both bounds. The bits measure initial side information, excluding table size, processing memory and edit descriptions.

For I = P, zero bits is exactly the descent theorem. For restricted I, zero bits may still require tracking history after the first edit. Finite horizons use words of length at most h. Their costs cannot decrease with h. For example, the chain 0 → 1 → 2 → 3 → 3 observed only by “at 3” has 2, 3, then 4 predictive classes at horizons 0, 1, 2. The cost rises from zero to one to two bits.

### 10.3 Factorial ambiguity from one kind of intervention

For n ≥ 2 let I consist of all perfect matchings between n labeled input and output ports. Each live edge carries one unit. P contains partial matchings, and q counts live edges. The three protocols below start from the same I.

- **Disable named input ports.** After a sequence of cuts, the total is n minus the number of distinct ports disabled. Zero initial bits suffice. To continue predicting, track which ports were cut. A count alone is insufficient on partial matchings.
- **Delete named edges.** Two distinct perfect matchings differ on some edge. Asking to delete that edge separates their counts in one step. All n! initial choices are distinguishable, giving exactly ⌈log₂(n!)⌉ bits. The predictor can use a permutation index.
- **Reveal one requested edge before encoding.** If only the outcome of that one deletion matters, membership of the edge suffices and both answers occur. Exactly one bit is necessary. The quantifier order changed from one message for every question to one message for a known question.

For four ports these costs are 0, 5 and 1 bits. If the unknown edge is revealed after encoding, even one future deletion already requires all five bits. A single observed cut still returns at most one bit. Predicting every possible answer in advance and observing one answer are different tasks.

The edits themselves are part of the modeling assumption. A device exposing only port controls cannot be treated as though every internal edge were addressable. If all labeled partial matchings can be initial states, port cuts distinguish their active input subsets, while edge cuts distinguish every partial matching. For n = 4 this gives 16 versus 209 predictive classes across all five current totals.

### 10.4 Consequence for learning and collective agency

Two controllers with identical present behavior may respond differently to an identical training update. Treat training examples as edit labels and held-out behavior as q. A shortest distinguishing training sequence witnesses a distinction needed for predicting learning. In a noisy experiment, repeat matched interventions and test predictions on withheld sequences. Finite agreement only supports the tested horizon and interface.

The same logic applies to a collective after local damage. Section 8's stored preference concerns which branch the system occupies. Here the hidden information concerns how the mechanism responds to modification. Neither quantity alone measures intelligence, causal direction or value to the organism. The concrete prediction is that a model sufficient for ordinary behavior can fail systematically after a specific, identifiable edit.

Run [`edits_check.py`](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/iterated_dynamics/edits_check.py) for exhaustive checks on four-state single-edit maps and matching systems with two through four ports.

## 11. A test on public planarian regeneration data

Can one stochastic edit of a binary outcome explain both the appearance of a double-headed pattern and the persistence of an established one? For cryptic and established histories, write p and t for their ordinary double-head rates, q and r for edited rates. A common outcome-only channel with probabilities a and b requires q = pa + (1−p)b and r = ta + (1−t)b. Hence q ≥ min(p,1−p) r. The published rates give a floor of 14.83% versus 1% observed. Even the two separate channels needed to fit the main point estimates must differ by at least 61.26 percentage points in one conditional probability.

This retrospective extension of section 10 excludes a specific coarse representation under comparable scoring and sampling assumptions. A shared nonlinear change in latent propensity remains viable. The [analysis and proof](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/regenerative_memory/REPORT.md) document prior work, source discrepancies, statistical sensitivity and a prediction for independent data. See [Durant et al. (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5443973/).

## 12. Memory seeds as initial conditions for a predictive flow

A talking point can guide reasoning from a broad concept toward narrower ones in a model using a Poincaré disk. This connects to the proposal that intuition can reuse saved reasoning traces. A cue can preserve the result of a useful operation, and the world model can use that result to reconstruct what matters for a later task.

### What must the cue recover?

Let c(x) be shared context available when storing and recalling a finite state x. Let W be a fixed model and Q a family of future questions. A question can be a sequence of rewrites followed by an observation. Define the signature σ(x) as the vector of correct answers to Q. The encoder stores a seed s before the question is revealed. The decoder reconstructs a representative x̂ = D_W(c,s) and runs the requested dynamics from it. Require σ(x̂) = σ(x).

With a free shared decoder and unrestricted seed labels, the exact fixed-length cost is

    B = ⌈log₂ max_c |{σ(x) : c(x) = c}|⌉.

Two signatures in one context must receive distinct seeds because some question separates them. Conversely, within each context index the signatures and reconstruct any representative. This is section 10's repair cost applied to memory. If Q includes every allowed rewrite word, the representatives are precisely members of the classes in section 9. If the encoder knows the question, take the worst individual question's cost instead. If context is available only at recall, this proof of sufficiency can fail.

### A single saved operation suffices on the six-site ring

Let the context be the initial count n. Future questions ask for the count after any word of E and C from section 9. There are infinitely many words but only 50 distinct answer functions on the 64 rings. Starting from the count function, prefix each rewrite until no new function appears. Closure and induction give exhaustiveness.

For n from 0 to 6 the numbers of signatures are 1, 1, 3, 2, 3, 1, 1. Thus two bits suffice and one bit cannot work. Here is a concrete seed that attains the bound.

1. In a mental copy, complement the ring if n < 3.
2. Erode once. Store the surviving count, encoded by rank among possible values for n.
3. At recall, initialize any ring with the original count and the same stored result. Run the requested word from that representative.

Example. At count two the ones can be one, two or three steps apart. Complementing and eroding produces respectively two, one or zero survivors. Those answers identify all the distinctions needed for every future count query. Even knowing the question at encoding cannot improve the worst case because this single question already needs three answers.

The same seed simply counts length-three windows filled with the majority symbol, choosing ones on ties. In contrast, storing raw values of a fixed subset of sites requires five sites even with the count provided. Exhaustive enumeration rejects every smaller subset. Five suffice because the count determines the last bit. This comparison concerns fixed site sampling only. A general two-bit encoder is already optimal. A fixed decoder, its operations and the initial count are shared resources.

### A goal is a special recall task

In section 8 two histories can end at the same forced total of 10. The current total then costs zero extra bits to recall. Predicting which settled target will be defended on release requires one bit if the selector is hidden and either branch is possible. Under intact coupling a cue that initializes both memories to the correct nonzero sign suffices for eventual branch recovery. It need not recover the original transient. If exact time courses matter, the sign alone can fail. If asymmetric cuts are allowed, even the mean can fail as section 9 shows.

This gives a test for a proposed memory cue. Hold visible context fixed and evaluate the questions on which different histories disagree. Retain a cue learned on ordinary recovery, then test on an unanticipated intervention. The planarian aggregates in section 11 constrain an outcome-only channel but do not show which cue an individual stores or reconstructs.

### Separating geometry from reconstruction

The disk suggests a search order from broad context to detailed candidates. The finite result requires no hyperbolic metric. To isolate geometry, hold the cue, candidate set, decoder storage and expansion budget fixed. Compare flat and hyperbolic search with and without replay of learned transitions on withheld questions. Score correct predictions by deadline and the number of candidates visited. An advantage confined to search speed supports a navigation claim. A shorter sufficient cue requires a separately specified restriction on encoding or decoding. With a free decoder a coordinate change alone cannot change the number of signatures.

Run [`seeds_check.py`](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/memory_seeds/seeds_check.py) to reproduce the construction and fixed-site comparison.

## 13. Problem solving by changing representations

Separate a problem into **givens**, **constraints**, and **what is sought**. The givens are premises or observations. The constraints determine which candidates are admissible. What is sought specifies an answer, proof, action, or optimum and how to recognize success. For an optimization problem, the objective and the required degree of optimality are part of the success criterion.

A **representation** gives the solver a vocabulary of states or expressions, a way to encode the given information and goal, and a set of available operations with costs. Arithmetic, algebraic rewriting, graph traversal, and sensorimotor action induce different operations. A constraint can appear as a test applied after a move, a restriction on which moves are allowed, or a property built into every state of the representation. All three can enforce the same requirement while inducing different search spaces.

The word problem is the general case of starting with a problem expressed in language. Its target might be equations, a graph, a program specification, a simulation, or another language with operations suited to the task. The working hypothesis is that a decisive part of problem solving often consists of finding or constructing the representation in which the problem becomes tractable. After translation, standard operations can do much of the remaining work.

### 13.1 Extracting the problem from language

Problem formulation begins with the wording and any available context. The solver has to extract the problem before it can judge which representation will make it easier. Extraction and representation choice can inform one another. Trying to encode a problem often exposes an ambiguity or a missing condition that was easy to overlook in prose.

| What to extract | What to record |
| --- | --- |
| Givens | The objects, quantities, relations, premises, and observations supplied. Preserve units, scope, and which object each statement concerns. |
| Constraints | The conditions a candidate must satisfy, including limits, dependencies, and permitted actions imposed by the task. Keep preferences and objectives distinct from hard requirements. |
| Goal | What the answer should provide, which unknowns it should determine, and what would count as success. |
| Rules of the starting representation | Which operations are available and when they apply. Record separately any domain rule used to connect the givens to the goal. A rule adopted to model the request is a modeling assumption. |

For each extracted claim, keep the supporting wording or observation. Distinguish explicit statements, consequences derived from them, and additional assumptions. Where several readings lead to different answers, retain the alternatives or ask a question that resolves the difference. A request can also be clear and still omit information needed for a unique answer. In that case an answer can state the dependence on the missing quantity or explain why the result is underdetermined.

**Example.** “One pump adds 6 L/min. A second starts five minutes later and adds 4 L/min. When have the pumps added 120 L?” The stated givens are the two rates and the five-minute delay. The goal is the first time at which 120 L has been added. Measure time from the first start. The second pump's contribution is constrained to zero until minute five. To use constant-rate accumulation through the requested time, assume each pump keeps operating after it starts. Adding the volumes then gives $6t+4(t-5)=120$ for $t\ge5$. The first pump alone adds 30 L by minute five, so the target occurs in this later interval and $t=14$ minutes. Without the second start time, the same algebra gives different valid answers for different starts. The missing information belongs in the formulation.

### 13.2 What a change of representation must preserve

For a discrete model let a representation $R$ give a directed graph of available operations with nonnegative edge costs. Encode the givens as a starting state and specify which terminal states provide evidence of success. Let $d_R$ denote the infimum of the costs of valid paths from that start to success, with value infinity when no such path exists. This is a benchmark for solution cost. An agent may spend more discovering a path, especially when information is partial.

A change $T$ from $R$ to $R'$ needs a justification for applying the result back to the original problem. For a witness, require a way to recover an admissible answer satisfying the original goal. For a certificate of impossibility, it can suffice that an original solution would imply target feasibility, so target infeasibility rules out original feasibility. For optimization, a recovered feasible answer needs a separate justification for any claimed bound or optimality. The change can discard distinctions that the required inference never uses.

If $T$ is an isomorphism of the weighted move graphs that preserves the start and terminal tests, $d_R=d_{R'}$. A shorter derivation comes from a change in the effective operations or state distinctions. A new rule can make an expensive sequence available as a cheap operation. A new parameterization can remove infeasible states from the search. A projection can expose an invariant that settles a question without reconstructing all the original detail. Section 5 gives a stronger preservation test for the full dynamics. Here preservation is relative to the answer or certificate being sought.

**Example.** Maximize $xy$ subject to $x+y=10$ and $x,y\ge 0$. Use the parameter $t=(x-y)/2$, so $x=5+t$, $y=5-t$, and $|t|\le 5$. The sum constraint is now built into every candidate. The objective becomes $25-t^2$. Nonnegativity of a square gives the upper bound, attained at $t=0$, and the inverse map gives $x=y=5$. This derivation works without enumerating candidate pairs. Any claim about a speedup against an algebraic solver depends on which rules that solver already has and what they cost.

For an impossibility example, retain only the counts of black and white squares on a chessboard with two opposite corners removed. Each domino covers one square of each color, so a necessary condition for any tiling is equality of the two counts. The removed squares have the same color, which violates that condition. The projection discards almost all of the board geometry and still gives a valid impossibility certificate.

### 13.3 The cost of a reformulation and the scope of an abstraction

Charge the work of finding or constructing the translation, applying it, solving the transformed problem, and recovering and checking the result. With a fixed operation and cost model, a candidate route has cost

$$
C_{\mathrm{find}}(T)+C_{\mathrm{encode}}(T)+C_{\mathrm{solve}}(R')+C_{\mathrm{recover}}(T).
$$

Here $C_{\mathrm{solve}}(R')$ includes the actual search and verification in the target space. A shorter ideal path in $R'$ may still be harder for a particular solver to find. Comparisons should use the same success criterion and report resources such as time, memory, computation, and external hints. For a reusable abstraction, charge its construction once and measure the savings and invocation cost across a family of problems. An abstraction can make one problem more expensive and still pay for itself on later problems.

This cost starts from a formulated problem. When evaluating a solver from natural-language input, also charge for extracting the formulation and resolving consequential uncertainty, including any external clarification.

One can analyze the ideal route using a graph whose nodes record the active representation and the solver state. It has edges for both inference and changes of representation. If this graph retains all original paths with their original costs and accepts only solutions valid for the original problem, its distance to success is at most $d_R$. It is strictly less when some mixed path, including its translations, has cost below $d_R$. This fact concerns the availability of a cheaper route. Finding the route within a resource budget remains a separate problem.

This is the connection to creativity and theory building. A solver may select a known representation or invent new objects, relations, and operations that make several problems easier at once. Grothendieck's “rising sea” describes building enough surrounding theory for a previously hard problem to become routine. A quantitative question is whether the new representation repays its construction cost on problems that were unavailable when it was built. [McLarty, *The Rising Sea*](https://www.cse.iitk.ac.in/users/nitin/courses/CS688-2022-23-II/pdfs/the-rising-sea.pdf)

The starting premise has direct precedents. Amarel studied how changing formulations affects search under specified initial and terminal conditions and feasible actions. Korf treated discovering a representation as search over representations and modeled transformations that can be composed. Kaplan and Simon studied people finding a representation of the mutilated checkerboard problem. Prior work also measures reformulation costs, and DreamCoder learns reusable operations for program synthesis. The open question for geometric cognition is whether the structure of a solver's current space predicts which change will help under a specified resource budget. [Amarel (1968)](https://courses.cs.umbc.edu/undergraduate/471/spring23/02/resources/MI3-Ch.10-Amarel.pdf#page=1) · [Korf (1980)](https://www.sciencedirect.com/science/article/abs/pii/0004370280900338) · [Kaplan and Simon (1990)](https://iiif.library.cmu.edu/file/Simon_box00069_fld05312_bdl0001_doc0001/Simon_box00069_fld05312_bdl0001_doc0001.pdf) · [Choueiry et al. (2005)](https://www.sciencedirect.com/science/article/pii/S000437020400195X) · [Ellis et al., *DreamCoder*](https://arxiv.org/abs/2006.08381)

### 13.4 FEL and world models

FEL (Formal English Language) can express the extracted formulation before translation. Attach each given, constraint, and requested result to its source, and record the modeling rules and unresolved choices separately. A solver can check the extracted formulation against the request before selecting a target representation. Where the target is formal, state and check the claim that lets a result transfer back. Score extraction fidelity separately from solution correctness so that a valid derivation from a misread constraint is counted as an interpretation error. [FEL and the World Model Format Specification](https://git.dmsinstitute.org/DMSI/world-model)

The world model can retain a transformation with its domain of applicability, required operations, transfer argument, known failure cases, and measured costs. This makes a solution method available to later problems, as the promotion in section 9 makes a composition available as an object at another level. An evaluation can hold out problem families or new combinations of known constraints and compare a fixed representation, a selection among supplied representations, and construction of new ones. Score correct results under the same full budget. Record how often the constructed representation itself transfers.

### 13.5 Structured representations and changes of their geometry

A point in a representation space can encode a composite object. For example, a plan can bind actions to roles, specify dependencies between actions, and group a sequence into a subplan. The subplan can then be an object that another plan uses. Language can express some of these structures. A usable translation must preserve the bindings and relations needed by the destination task. Two descriptions can mention the same actions and still imply different plans.

This gives a way to operationalize the flow-field proposal on a finite graph. On a fixed representation, the current state affects the distribution over subsequent inference steps. A higher-order controller can also select a different representation or introduce a candidate operation. Reasoning can test a provisional connection by checking which consequences follow from it. A verified composition can be promoted to a reusable operation, with its conditions of use and a route back to the constituent steps. The operation then becomes an object that higher-order reasoning can inspect, use, or compose again. These are candidate mechanisms for the flow-field account.

Distinguish a change in **search order** from a change in **available operations**. A new geometry can prioritize paths on the same move graph and save search effort while leaving the shortest valid path unchanged. A verified macro can shorten the path counted in solver operations, though executing it may still require all the constituent actions. An abstraction can also change the problem graph by identifying states whose distinctions are irrelevant to the goal. Its apparent savings count only if the returned answer passes the original success test. Report the cost of constructing and invoking a macro or abstraction, and separate reasoning cost from physical execution cost.

To measure how retrieval affects FEL reasoning, compare two conditions. Give the solver a reference set of relevant passages in one and passages returned by a retrieval method in the other. Score evidence coverage, extraction of givens and constraints, and correctness of the solution separately. This helps determine whether a gain comes from finding the material or from reasoning over it.

## 14. The mechanism of transfer between spaces

A correspondence is a relation an observer can specify between representations. When a cognitive or artificial system uses it, a causal process must make distinctions in one representation available to the operations of the other. The process may be a direct projection, a learned interface, a distributed recurrent interaction, or a computation using variables shared between the two representations. The spaces can be distinguished operationally even when their physical implementations overlap.

Let $x(t)$ and $y(t)$ be source and receiving states, $z(t)$ a state that can control coupling, and $u(t)$ a separate contextual input. One candidate model is

$$
\dot y = F(y,z) + B(z)\phi(x) + D u(t).
$$

Here $\phi(x)$ gives source features, $B(z)$ weights or selects those features for transfer, and $F$ governs receiving dynamics. The resulting response can depend on the source history, the receiver's initial condition and persistence, and the dynamics of the control state. An explanation must say what supplies and updates these states in the concrete system. Anatomy can constrain which directions are available, while learned or changing dynamics can determine which are effective on a given trial. Cortical communication subspaces and context-dependent recurrent computation provide relevant precedents. [Semedo et al. (2019)](https://doi.org/10.1016/j.neuron.2019.01.026) · [Mante et al. (2013)](https://www.nature.com/articles/nature12742)

**Worked dissociation.** Suppose a source holds a binary distinction $x$, an interface copies it to a receiver register $y$, and the report reads $y$. Compare transfer of both values with an independent readout of the source and a direct receiver test that writes the same values to $y$. For the idealized failures below, a pass means both values can be distinguished.

| Intervention | Source test | Direct receiver test | Transfer test |
| --- | --- | --- | --- |
| Clamp the source to a constant | Fail | Pass | Fail |
| Set the transmitted value to a constant | Pass | Pass | Fail |
| Set the final report to a constant | Pass | Fail | Fail |

The abstract correspondence $y=x$ remains specifiable throughout. The pattern of failures locates which part of the artificial system has stopped realizing it under these interventions. In a recurrent system, the tests also have to distinguish altered coupling from failure to maintain a state that was briefly available. Probes at multiple times can help distinguish the two. This is the cross-representation counterpart to cutting and replaying the remote error signal in section 7.

### 14.1 An artificial test with joint-embedding prediction

LeCun's joint-embedding predictive architecture (JEPA) gives an explicit computational example. A context encoder and a target encoder produce representations, and a predictor estimates the target representation from the context representation, optionally conditioned on other variables. The predictor implements a transformation the system can use. The embeddings can belong to the same modality. Their role as concept or semantic states would need independent evidence. [LeCun (2022), §4.4](https://openreview.net/pdf/315d43ba26f55357a84cec9a7ed15a6610094f79.pdf#page=24)

Compare a fixed projection, a context-conditioned single-step predictor, and a recurrent interface using the same source and destination representations where feasible. For example, represent a plan with precedence and subroutine structure, then transfer it to a language system for revision. Hold out assignments of known actions to new roles and plans of unseen depths. Check that both precedence and grouping survive in the revision and can be used when reconstructing a plan. Intervene on the interface and test each endpoint independently as in the worked dissociation.

When the target embedding is learned jointly with the predictor, low prediction error can coexist with loss of distinctions needed downstream. Specify those distinctions and tests before training. Success would establish a way to implement this transfer in an artificial system. A fixed projection that preserves the same relations and generalizes as well would reduce the case for recurrent coupling on that task.

### 14.2 Conceptual and semantic representations

*Concept space* is a working term for a possible source representation. *Semantic space* here concerns meaning available to linguistic operations. The theory leaves open how concepts relate to conscious experience, percepts, and goals, and whether a concept is best represented as a point, a region, a trajectory, or a recursively composed object. A separate conjecture is that the source space may be more constrained by the system's organization than its linguistic semantics. Such a difference would need evidence about what can vary independently and what must be learned.

An operational test can proceed without fixing a universal definition of a concept. Specify a distinction and a family of queries or actions in which it matters. Seek a source representation that carries the distinction across changes in wording, context, and response. Then test whether a specified mapping makes it usable in the receiving space. A representation can preserve precedence while dropping exact wording, or preserve wording while losing which event is a prerequisite. Which distinction must survive depends on the task. This extends the question-family criterion in section 12 to transfer between systems with different operations.

## 15. Cross-modal transfer and the action–language connection

The Project Prakash study of Molyneux's question found that newly sighted participants could match shapes within touch and within vision while initially struggling to match shapes across the two modalities. Cross-modal performance improved after sight onset. This motivates a distinction between within-space proficiency and the ability to transfer between spaces. The result leaves room for improvements in visual shape representation as well as changes in cross-modal alignment. [Held et al. (2011)](https://www.nature.com/articles/nn.2795) · [Schwenkler (2012)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3485845/)

The same distinction allows separate representations to share hierarchical machinery. Action plans can group movements into subgoals and larger plans. Language can group words into constituents and larger structures. One hypothesis is that linguistic composition reuses some of the machinery for selecting and maintaining hierarchical units in action. Overlapping basal ganglia activity during tool use and syntax and reported behavioral transfer make shared machinery testable. The stronger proposal about evolutionary reuse remains open. Test whether measures generalize across action and language specifically with hierarchy depth, controlling for sequence length and difficulty, and vary conceptual-to-language transfer separately from syntax. [Thibault et al. (2021)](https://pubmed.ncbi.nlm.nih.gov/34762470/)

## 16. Teaching a learner to change representations

A Socratic tutor can treat a learner's current formulation as a hypothesis. Questions probe which givens the learner has registered, what they think the goal is, which constraints they take to be binding, and what moves they think are available. The next question can then target the barrier. A misconception about an operation calls for a different question from an unnecessary constraint or a representation that makes a useful invariant hard to see. Jane Street's `socratic-tutor` supplies a baseline dialogue with a diagnostic and one question at a time. The extension here is to use representational change to choose the questions. [Jane Street's Socratic tutor](https://github.com/janestreet/agent_skills/tree/master/socratic-tutor)

For the pump example, first ask which quantities are stated and when each pump begins to contribute. If the learner has the givens and constraint, ask what changes at minute five. For the product example, ask “What changes if we add the same amount to one number that we subtract from the other?” If the learner sees that the sum is preserved, a later question can ask how to express every candidate using that one change. FEL can keep the constraints and the rationale for a hint explicit while the dialogue remains in ordinary language. The tutor can also ask the learner what must be preserved when carrying the answer back.

The proposed test compares a Socratic tutor using these probes against a tutor using the same model and question budget with ordinary step-guided hints. Measure correct understanding of the initial problem, time and guidance needed, and whether the learner independently selects and justifies a useful representation on an unseen problem. Vary surface wording and retain the underlying constraint in some transfer problems. Change the constraint in others so that copying the previous method can fail. Performance under these changes tests whether the learner acquired a reusable transformation and its conditions of use.

## Status

The finite protocol yields theorems. The proposed connection from learning and integration to basin changes requires experiments. General identification of endogenous goals, privileged boundaries and a predictive learning law remain open. No claim of novelty or complete formalization of TAME is made.

Sections 13–16 give operational definitions, worked examples, and proposed tests. The reformulation and interface examples establish specific logical distinctions under their stated assumptions. The proposed geometric criterion, tutoring results, and the mechanism of shared hierarchy in action and language remain open.

See [`goals_check.py`](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/goal_identification/goals_check.py) for section 6 and [`unified_check.py`](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/iterated_dynamics/unified_check.py) for exhaustive finite checks. The [iterated dynamics examples](https://git.dmsinstitute.org/DMSI/tame-wm/src/branch/main/tests/iterated_dynamics) include earlier checks.
