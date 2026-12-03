# Method and Configuration Notes

[Project overview](../README.md) · [Agent implementation](../agents/SAGE.py) · [Agent configuration](../cfgs/agent/SAGE.yaml)

## Schedule Conventions

The framework diagram expresses handover and value transfer using increasing student weights. The code stores the complementary teacher weights:

| Configuration | Meaning in the code | Diagram convention or objective |
| --- | --- | --- |
| `alpha_schedule` | Probability of selecting the state teacher for data collection | `1 - alpha_k`, where `alpha_k` is the student's rollout probability |
| `beta_schedule` | Weight on teacher Q-value matching in the visual critic loss | `1 - beta_k`, where `beta_k` weights the student's own TD loss |
| `nce` | Enables asymmetric state-vision contrastive alignment | The InfoNCE representation objective |
| `multistep` | Number of steps in critic targets | Multi-step return; auxiliary prediction uses one-step transitions |

The task configurations decrease the teacher weights over training. This increases the student's rollout share and its own TD weight, consistent with the schematic above. The implementation trains Gaussian latent-transition predictors with negative log likelihood and uses two independently augmented visual views for contrastive alignment.

Schedules are evaluated in policy decision steps, while training budgets are specified in environment frames. With the default `action_repeat=2`, these counts differ by a factor of two; see [frame accounting](reproducibility.md#frames-decisions-and-schedules).

## Implementation Map

| Component | Implementation in `agents/SAGE.py` |
| --- | --- |
| State and visual auxiliary prediction | `StateAuxiliaryTask`, `ObsAuxiliaryTask`, `update_auxiliary_task` |
| EMA teacher action distillation | `update_actor` |
| Visual TD learning and teacher value matching | `update_critic` |
| Scheduled behavior selection and visual evaluation | `act` |
| Optimization and target updates | `update` |

The visual actor is optimized by action distillation rather than a policy gradient through the visual critic. The visual critic supplies a learning signal to the image encoder. The training code keeps both branches, but `act(..., eval_mode=True)` uses only `obs_encoder` and `obs_actor`; simulator state is not read on that inference path. The standalone checkpoint evaluator strictly loads all exported networks for compatibility even though visual inference uses only those two modules.
