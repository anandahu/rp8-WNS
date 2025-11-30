# RP8 Paper to Code Implementation Mapping

This document maps each component from the research paper to its corresponding implementation in the codebase.

---

## 1. MDP Formulation

### 1.1 State Space (S)

| Paper Specification | Code Implementation | File Location |
|---------------------|---------------------|---------------|
| **State Definition:** Transmission power of each node `S^k_i,t` | `self.nodes[i]['power']` | [`wmn_env.py:23`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L23) |
| **State Dimension:** 1D (power only) | **Enhanced to 4D:** `[Power, Delay, Interference, SINR_min]` | [`wmn_env.py:13`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L13) |
| **State Vector:** `S_t = [S^k_1,t, ..., S^k_n,t]` | `states = np.array([...])` in `get_full_state()` | [`wmn_env.py:32-45`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L32-L45) |

**Code Enhancement:**
```python
# Paper: Single value (power)
# Code: 4-dimensional state per agent
state = np.array([power, delay, interference, sinr_min])
```

---

### 1.2 Action Space (A)

| Paper Specification | Code Implementation | File Location |
|---------------------|---------------------|---------------|
| **Action Types:** 3 discrete actions | `action_dim = 3` | [`wmn_env.py:14`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L14) |
| **a = 0:** Increase power by ΔS | `new_power = min(current_power + DELTA_S, MAX_POWER)` | [`wmn_env.py:80`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L80) |
| **a = 1:** Decrease power by ΔS | `new_power = max(current_power - DELTA_S, 0)` | [`wmn_env.py:82`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L82) |
| **a = 2:** Keep power unchanged | `new_power = current_power` | [`wmn_env.py:84`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L84) |
| **Power adjustment:** ΔS = 10 | `DELTA_S = 10` | [`wmn_env.py:10`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L10) |

**Exact Match:** ✅ Code implements paper's action space precisely.

---

### 1.3 Reward Function (R)

| Paper Component | Code Implementation | File Location |
|-----------------|---------------------|---------------|
| **Dependency:** R depends on E2E delay and transmission power | `reward, total_delay, total_power = _calculate_reward()` | [`wmn_env.py:92`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L92) |
| **Total Power:** P_t = Σ power_i | `P_t = states[:, 0].sum()` | [`wmn_env.py:109`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L109) |
| **Average Delay:** T_S | `T_S = states[:, 1].mean()` | [`wmn_env.py:110`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L110) |
| **Reward Modes:** Paper implies single reward | **Two modes:** `"balanced"` and `"gaussian"` | [`wmn_env.py:100-151`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L100-L151) |

**Paper Reward Formula:**
```
R(S) = f(P_t, T_S)  [Power-delay tradeoff]
```

**Code Implementation:**
```python
# Balanced mode (default)
term1 = -w1 * np.log(P_t + 1.0)     # Power penalty
term2 = -w2 * T_S                    # Delay penalty  
term3 = w3 * gaussian_fitness        # Balance fitness
reward = term1 + term2 + term3

# Weights: w1=0.4, w2=0.4, w3=0.2
```

---

### 1.4 Transition Function (P)

| Paper Specification | Code Implementation | File Location |
|---------------------|---------------------|---------------|
| **State Transition:** `P(S_{t+1} | S_t, a_t)` | Deterministic: `self.nodes[i]['power'] = new_power` | [`wmn_env.py:86`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L86) |
| **Next State:** Based on action execution | `next_states = self.get_full_state()` | [`wmn_env.py:89`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L89) |

---

## 2. Multi-Agent RL Algorithm

### 2.1 Self-Coordinated MADDPG

| Paper Component | Code Implementation | File Location |
|-----------------|---------------------|---------------|
| **Algorithm Name:** Self-Coordinated MADDPG | `class SelfCoordinatedMADDPG` | [`self_maddpg.py:10`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L10) |
| **Number of Agents:** N nodes | `self.N = env.N` | [`self_maddpg.py:18`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L18) |
| **Actor Networks:** One per agent | `self.actors = [ActorNetwork(...) for _ in range(N)]` | [`self_maddpg.py:26-30`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L26-L30) |
| **Critic Networks:** One per agent | `self.critics = [CriticNetwork(...) for _ in range(N)]` | [`self_maddpg.py:33-37`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L33-L37) |
| **Target Networks:** For stable learning | `self.target_actors`, `self.target_critics` | [`self_maddpg.py:40-52`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L40-L52) |

---

### 2.2 Coordination Mechanism

| Paper Component | Code Implementation | File Location |
|-----------------|---------------------|---------------|
| **Coordination Signal:** g^k_n from paper | `coord_signals = self._get_coordination_signals(states)` | [`self_maddpg.py:77-102`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L77-L102) |
| **Coordination Modes:** Paper mentions self-coordination | **4 modes:** `"soft"`, `"diag0"`, `"diag1"`, `"binary"` | [`self_maddpg.py:77`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L77) |
| **Soft Coordination (Default):** Weighted attention | `attention = F.softmax(scores, dim=2)` | [`self_maddpg.py:88`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L88) |

**Paper Formula:**
```
g^k_n = coordination_signal(S)
```

**Code Implementation:**
```python
# Soft mode (attention-based)
scores = torch.matmul(states, states.transpose(1, 2))
attention = F.softmax(scores / sqrt(d), dim=2)
coord_signals = torch.matmul(attention, states)
```

---

### 2.3 Actor Network

| Paper Component | Code Implementation | File Location |
|-----------------|---------------------|---------------|
| **Input:** Local state s_i + coordination g_n^k | `forward(state, coord_signal)` | [`actor_critic.py:18`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L18) |
| **Architecture:** Multi-layer perceptron | 3 fully-connected layers | [`actor_critic.py:14-16`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L14-L16) |
| **Output:** Action probabilities | `probs = F.softmax(logits, dim=-1)` | [`actor_critic.py:26`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L26) |
| **Action Sampling:** Gumbel-Softmax for differentiability | `gumbel_softmax(logits, dim=-1, hard=True)` | [`self_maddpg.py:158`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L158) |

**Network Structure:**
```python
Layer 1: Linear(state_dim + coord_dim, hidden_dim=128)
ReLU activation
Layer 2: Linear(hidden_dim, hidden_dim)
ReLU activation  
Layer 3: Linear(hidden_dim, action_dim=3)
Softmax output
```

---

### 2.4 Critic Network

| Paper Component | Code Implementation | File Location |
|-----------------|---------------------|---------------|
| **Input:** All states S + All actions A | `forward(states, actions)` | [`actor_critic.py:46`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L46) |
| **Centralized Training:** Uses global information | `states.flatten()` + `actions.flatten()` | [`actor_critic.py:48`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L48) |
| **Output:** Q-value | `return self.fc3(x)` (scalar) | [`actor_critic.py:51`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L51) |

**Network Structure:**
```python
Input: concat([all_states, all_actions])
Layer 1: Linear(full_state_dim + full_action_dim, 128)
Layer 2: Linear(128, 128)
Layer 3: Linear(128, 1)  # Q-value
```

---

### 2.5 Training Algorithm

| Paper Step | Code Implementation | File Location |
|------------|---------------------|---------------|
| **1. Sample minibatch** | `batch = self.buffer.sample(batch_size)` | [`self_maddpg.py:112`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L112) |
| **2. Compute target Q-value** | `y = rewards + γ * next_Q` | [`self_maddpg.py:134-139`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L134-L139) |
| **3. Update Critic** | `critic_loss = MSELoss(current_Q, target_Q)` | [`self_maddpg.py:140-147`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L140-L147) |
| **4. Update Actor** | `actor_loss = -Q(s, μ(s))` (policy gradient) | [`self_maddpg.py:149-161`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L149-L161) |
| **5. Soft update targets** | `θ' ← τθ + (1-τ)θ'` | [`self_maddpg.py:164-166`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L164-L166) |
| **Discount factor γ** | `gamma = 0.95` | [`self_maddpg.py:60`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L60) |
| **Soft update τ** | `tau = 0.01` | [`self_maddpg.py:61`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L61) |

---

## 3. Training Procedure

### 3.1 Main Training Loop

| Paper Component | Code Implementation | File Location |
|-----------------|---------------------|---------------|
| **Episodes** | `for episode in range(1, MAX_EPISODES + 1)` | [`main.py:36`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L36) |
| **Steps per episode** | `for t in range(MAX_STEPS_PER_EPISODE)` | [`main.py:41`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L41) |
| **Environment reset** | `states = env.reset()` | [`main.py:37`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L37) |
| **Choose actions** | `actions = agent.choose_actions(states)` | [`main.py:45`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L45) |
| **Environment step** | `next_states, reward, done, info = env.step(actions)` | [`main.py:46`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L46) |
| **Store transition** | `agent.buffer.push(states, actions, reward, next_states)` | [`main.py:49`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L49) |
| **Learning** | `agent.learn(BATCH_SIZE)` | [`main.py:57`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L57) |

**Hyperparameters:**
```python
MAX_EPISODES = 100
MAX_STEPS_PER_EPISODE = 50  
BATCH_SIZE = 64
TRAINING_START_STEP = 500  # Warm-up period
```

---

### 3.2 Evaluation Phase

| Paper Component | Code Implementation | File Location |
|-----------------|---------------------|---------------|
| **Deterministic policy** | `actor.eval()` mode | [`main.py:133-134`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L133-L134) |
| **Greedy action selection** | `action = torch.argmax(probs, dim=1)` | [`main.py:153`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L153) |
| **Evaluation episodes** | `EVAL_EPISODES = 20` | [`main.py:14`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L14) |
| **Metrics logging** | Saved to `evaluation_log.csv` | [`main.py:179-183`](file:///c:/Users/ASUS/Downloads/RP8/main.py#L179-L183) |

---

## 4. WSN-DS Dataset Integration (New Addition)

### 4.1 Data Preprocessing

| Dataset Feature | Code Extraction | File Location |
|----------------|-----------------|---------------|
| **Original Features:** 19 columns | Selected 7 key features | [`data_preprocessing.py:26-34`](file:///c:/Users/ASUS/Downloads/RP8/data_preprocessing.py#L26-L34) |
| **Expaned Energy** → Power | `power = row['Expaned Energy']` | [`data_preprocessing.py:105`](file:///c:/Users/ASUS/Downloads/RP8/data_preprocessing.py#L105) |
| **Dist_To_CH** → Delay | `delay = row[' Dist_To_CH']` | [`data_preprocessing.py:106`](file:///c:/Users/ASUS/Downloads/RP8/data_preprocessing.py#L106) |
| **DATA_R** → Interference | `interference = row[' DATA_R']` | [`data_preprocessing.py:107`](file:///c:/Users/ASUS/Downloads/RP8/data_preprocessing.py#L107) |
| **Derived SINR** | `sinr = power / (dist_CH_To_BS + ε)` | [`data_preprocessing.py:112-115`](file:///c:/Users/ASUS/Downloads/RP8/data_preprocessing.py#L112-L115) |
| **Action Derivation** | From power changes between time steps | [`data_preprocessing.py:120-138`](file:///c:/Users/ASUS/Downloads/RP8/data_preprocessing.py#L120-L138) |

---

### 4.2 Supervised Pre-training

| Phase | Code Implementation | File Location |
|-------|---------------------|---------------|
| **Phase 1: Supervised Learning** | Train on real data | [`supervised_pretraining.py`](file:///c:/Users/ASUS/Downloads/RP8/supervised_pretraining.py) |
| **Behavioral Cloning Network** | Matches ActorNetwork structure | [`supervised_pretraining.py:23-37`](file:///c:/Users/ASUS/Downloads/RP8/supervised_pretraining.py#L23-L37) |
| **Loss Function** | CrossEntropyLoss for action prediction | [`supervised_pretraining.py:54`](file:///c:/Users/ASUS/Downloads/RP8/supervised_pretraining.py#L54) |
| **Early Stopping** | Patience = 15 epochs | [`supervised_pretraining.py:103`](file:///c:/Users/ASUS/Downloads/RP8/supervised_pretraining.py#L103) |
| **Phase 2: Weight Transfer** | Initialize MARL actors | [`pretrained_init.py:36-72`](file:///c:/Users/ASUS/Downloads/RP8/pretrained_init.py#L36-L72) |
| **Phase 3: RL Fine-tuning** | Continue with MADDPG | [`train_twophase.py:100-150`](file:///c:/Users/ASUS/Downloads/RP8/train_twophase.py#L100-L150) |

---

## 5. System Architecture Comparison

### Paper → Code Mapping

```
RP8 Paper Architecture                    Code Implementation
========================                  =====================

┌─────────────────────┐                  ┌─────────────────────┐
│  WMN Environment    │                  │  WMNEnvironment     │
│  - N nodes          │   ───────────►   │  - wmn_env.py       │
│  - Power adjustment │                  │  - Simulation logic │
└─────────────────────┘                  └─────────────────────┘
          │                                        │
          │ State S_t                              │ get_full_state()
          ▼                                        ▼
┌─────────────────────┐                  ┌─────────────────────┐
│  Self-Coordinated   │                  │ SelfCoordinatedMADD │
│  MADDPG Algorithm   │   ───────────►   │  - self_maddpg.py   │
│  - N Actors         │                  │  - Coordination     │
│  - N Critics        │                  │  - Learning logic   │
└─────────────────────┘                  └─────────────────────┘
          │                                        │
          │ g^k_n signals                          │ _get_coordination_signals()
          ▼                                        ▼
┌─────────────────────┐                  ┌─────────────────────┐
│  Actor Networks     │                  │  ActorNetwork       │
│  - State + Signal   │   ───────────►   │  - actor_critic.py  │
│  - Output: Actions  │                  │  - 3 FC layers      │
└─────────────────────┘                  └─────────────────────┘
          │                                        │
          │ Actions A_t                            │ choose_actions()
          ▼                                        ▼
┌─────────────────────┐                  ┌─────────────────────┐
│  Critic Networks    │                  │  CriticNetwork      │
│  - Global S + A     │   ───────────►   │  - actor_critic.py  │
│  - Output: Q-value  │                  │  - Centralized      │
└─────────────────────┘                  └─────────────────────┘
```

---

## 6. Key Differences & Enhancements

### Paper vs Code

| Aspect | Paper | Code Implementation | Reason |
|--------|-------|---------------------|--------|
| **State Dimension** | 1D (power) | **4D** (power, delay, interference, SINR) | Richer state representation |
| **Reward Function** | Single formulation | **2 modes** (balanced, gaussian) | Flexibility for ablation studies |
| **Coordination** | Self-coordination mentioned | **4 modes** (soft, diag0, diag1, binary) | Research on coordination strategies |
| **Dataset** | Simulated only | **WSN-DS integration** + simulation | Real-world data grounding |
| **Training** | Single-phase RL | **Two-phase** (supervised + RL) | Faster convergence |

---

## 7. Complete File-to-Paper Mapping

| Paper Section | Primary Code Files | Purpose |
|---------------|-------------------|---------|
| **Section 3.1: Problem Description** | [`wmn_env.py`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py) | MDP formulation & environment |
| **Section 3.2: System Model** | [`wmn_env.py:47-64`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env.py#L47-L64) | Interference & SINR calculation |
| **Section 4: Algorithm** | [`self_maddpg.py`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py) | Self-Coordinated MADDPG |
| **Section 4.1: Actor Network** | [`actor_critic.py:5-29`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L5-L29) | Policy network |
| **Section 4.2: Critic Network** | [`actor_critic.py:32-51`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L32-L51) | Value network |
| **Section 4.3: Coordination** | [`self_maddpg.py:77-102`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L77-L102) | Coordination signals |
| **Section 5: Experiments** | [`main.py`](file:///c:/Users/ASUS/Downloads/RP8/main.py) | Training & evaluation |
| **Dataset (Enhancement)** | [`data_preprocessing.py`](file:///c:/Users/ASUS/Downloads/RP8/data_preprocessing.py) | WSN-DS integration |
| **Pre-training (New)** | [`supervised_pretraining.py`](file:///c:/Users/ASUS/Downloads/RP8/supervised_pretraining.py) | Behavioral cloning |

---

## 8. Verification Checklist

Use this to verify paper-code correspondence:

- [x] **MDP State Space:** Power + enhancements (4D) ✅
- [x] **MDP Action Space:** 3 discrete actions (Inc/Dec/Keep) ✅
- [x] **MDP Reward:** Power-delay tradeoff ✅
- [x] **Algorithm:** Self-Coordinated MADDPG ✅
- [x] **Coordination Mechanism:** Attention-based signals ✅
- [x] **Actor Architecture:** State + Coord → Actions ✅
- [x] **Critic Architecture:** Global S+A → Q-value ✅
- [x] **Training Procedure:** Episode-based learning ✅
- [x] **Evaluation:** Deterministic policy testing ✅
- [x] **Dataset Integration (New):** WSN-DS preprocessing ✅

---

## Summary

**Core Paper Components:** Fully implemented ✅  
**Key Enhancements:** 
- Richer state representation (4D vs 1D)
- Multiple reward modes for ablation
- Multiple coordination strategies  
- Real dataset integration with supervised pre-training

**Code Quality:** 
- Clean separation of concerns
- Modular architecture
- Extensive documentation
- Ready for research experiments

All major components from the RP8 paper are implemented with additional enhancements for research flexibility and real-world applicability.
