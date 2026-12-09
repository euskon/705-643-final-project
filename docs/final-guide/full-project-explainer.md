# Finding climbable rock from the air: the whole project explained

*Zachary Freund and Yixian Li, Johns Hopkins University, course EN.705.643. Results as of 6 December 2026.*

## 1. The project in short

**The question.** Climbers find new cliffs by word of mouth and by walking. Can a computer look at a laser scan taken from an aircraft and say which parts of a cliff people could climb? And does it need the full 3D scan, or is a flat, top-down height map enough?

**What we did.** We collected free scans of 42 United States climbing areas, built our own labelled examples (none existed), trained 2D and 3D neural networks, and tested them on cliffs they had never seen.

**What we found.**

1. The networks can partly tell climbable from non-climbable rock near where they were trained. They beat simple rules such as "taller walls are climbable", but not by a wide margin.
2. From scratch, 2D and 3D networks are about equal. First training the 3D networks on a related task (naming terrain types) gives a small lead near the training region, and averaging nine of them works best.
3. Nothing works reliably in a new region. At our hand-checked site in Arkansas, most scores are only a little better than guessing.
4. The main limit is the labels, especially trustworthy examples of rock that is *not* climbable.

## 2. The data

**The laser scans.** LiDAR (light detection and ranging) fires laser pulses from an aircraft and times the echoes, giving millions of 3D points called a *point cloud*. One pulse can return several echoes, for example a leaf and then the ground behind it. We use the free national scans from the United States Geological Survey. An aircraft looks down, so steep rock gets only a few points per square metre. Cracks and handholds are invisible. Wall height, steepness, overall shape and vegetation are visible.

**Where the climbs are.** A *route* is one climb, and a *crag* is a cliff with routes on it.

| Source | What it gives | How we use it |
|---|---|---|
| Mountain Project (climbing website) | Names, grades and lengths, but only one rough map pin per cliff, 10–500 m off | Choosing areas and confirming that a route is real; never as a location |
| OpenStreetMap (free public map, also edited through openclimbing.org) | The start point of individual routes | Climbable examples: 1,635 routes whose name or link matched Mountain Project |
| Our own visits to Horseshoe Canyon Ranch, Arkansas (24–25 October 2026) | 126 points marked climbable and 60 marked not climbable, recorded with a handheld GPS (satellite positioning) unit | Testing only: the most trustworthy labels we have |

**Finding the walls.** We turn each scan into a 1 m grid of bare ground height, ignoring trees. A grid cell is *wall* if the ground there slopes at least 50° and rises at least 4 m within a 5 m square.

**Moving each point onto the rock.** A recorded point is where someone stood, often metres from the cliff, and GPS is 3–10 m off under a wall. So each point moves to a wall within 20 m that is at least 6 m tall and starts near the height where the person stood. It moves straight toward the wall, so neighbouring routes keep their spacing. Points with no such wall are dropped. ([Picture of one route being moved](../figures/v4/snapping/drive_by_crag_3_steps.png).)

The Horseshoe points got an extra check. Two copies of Claude, an artificial intelligence model, looked at a map and a side view of every point. They agreed on 89%, and a third settled the rest. They moved 15 points, dropped 13, and rated their confidence in each. No person reviewed these decisions.

**Examples of "not climbable".** Nobody records these, so we made most of them by rule:

- **Gap examples (1,049):** wall 10–40 m from the nearest known route, at crags where at least 60% of the listed routes are mapped. The idea is that climbers would have used it if it were good.
- **Remote examples (202):** cliff more than 300 m from any known climbing. These may just be undiscovered, so they get low confidence (0.4 of 1).
- **Hand-checked examples (20):** the Horseshoe points that survived all checks.

**The gap rule is often wrong.** We tested it against our Horseshoe labels. It was right about 46% of the time when half the routes were treated as known, 75% at three-quarters known and 87% at nine-tenths. Randomly chosen wall did about as well or better. Each test had fewer than 20 checkable points, so these are rough figures.

**What one example looks like.** Each example is a 20 × 20 m square of the scan, at full height, centred on the foot of the wall and thinned to one point per 0.25 m cube. The label sits on a strip of rock face up to 5 m wide, running from the foot to the top. We pick up to 12 points in each of four height bands, so at most 48 points carry the label. Everything else is context. Climbable and non-climbable examples are built by exactly the same rule (section 6 shows why this matters).

**Splitting the data.** Examples within 150 m of each other stay together, so no crag is in both training and testing.

| Group | Climbable | Not climbable | Purpose |
|---|---|---|---|
| Training | 927 | 802 | The networks learn from these |
| Validation | 133 | 258 | Choosing the best version of each network and the yes/no cutoff |
| Full test | 191 | 211 | Final scoring; includes the two groups below |
| – Red River Gorge, Kentucky | 121 | 155 | New crags in a region the networks trained on; labels made by rule |
| – Horseshoe Canyon, Arkansas | 50 | 20 | A region never used in training; labelled on site |

That is 2,522 examples in total, and 81% come from Red River Gorge. Many Horseshoe points were lost for being too close together or having too few laser points on the rock.

## 3. The models

A *neural network* learns patterns from labelled examples by adjusting its internal numbers, called *weights*.

**2D (Yixian).** The square becomes a top-down image of 40 × 40 cells. The main version stores how fast the ground rises going east and going north. An "in-between" version stores the lowest echo, highest echo and number of echoes per cell. The network is ResNet-18, a standard image network. We tried three starts: from random weights; from weights learned on ImageNet (a large photo collection) with only the last layer trained; and from ImageNet weights with everything trained.

**3D (Zachary).** These networks read points directly: 4,096 per example. They group each point with its neighbours and repeat this over wider distances (1.5, 3, 6, then 12 m). We used three designs: **PointNet++**, the classic one (1.1 million weights); **PointNet++ multi-scale**, which looks at two distances at each step (3.2 million); and **PointNeXt-S**, a newer, small one (0.8 million).

Besides its position relative to its neighbours, each point carries four facts: height above the lowest ground within 10 m; how upright the surface is; how flat the surface is; and how strongly it reflected the laser, ranked within its own square because raw brightness differs between surveys.

**Pretraining: learning terrain first.** Pretraining means learning a related task that has plenty of data. We gave 2.1 billion points automatic labels: *ground* (slope under 30°), *vegetation* (an earlier echo, or marked as plants by the data provider), *cliff* (60° or steeper and within 2 m of a wall) and *steep terrain* (the rest). Whole areas were set aside for checking, and Horseshoe and all test crags were left out. PointNet++ and PointNeXt-S began from weights learned on S3DIS, the Stanford 3D Indoor Spaces scans, and then learned this task from height above ground and flatness only. The other facts would have given the answer away. They learned it reasonably well: the overlap between predicted and labelled cliff points was 0.50 on validation areas and 0.56 on test areas (1 is perfect).

**Fine-tuning: learning climbability.** Next, each network learned climbable versus not. A network has an *encoder* (summarises the shape), a *decoder* (passes the summary back to each point) and a *head* (gives the answer). We compared four recipes:

| Recipe | Name in the code | What happens |
|---|---|---|
| From scratch | `scratch` | Random start, no pretraining; everything trains |
| Encoder frozen | `decoder_head` | Pretrained; the encoder stays fixed except its first layer |
| All layers | `full_discriminative` | Pretrained; everything trains, with older layers changing more slowly |
| Gradual | `gradual_unfreeze` | Pretrained; the head trains first, the decoder joins at epoch 3 and the encoder at epoch 6 |

**Training settings (3D).** An *epoch* is one round of training, here 2,400 examples, half climbable, with more trusted examples drawn more often. Runs lasted up to 25 epochs and stopped after 10 without improvement on validation. Each used batches of 16, the AdamW training method with a mild penalty on large weights (0.01), and a learning rate (the size of each adjustment) of 0.0005–0.001 that rose for 2 epochs and then fell smoothly. We kept a running average of the weights, and less trusted "not climbable" labels were enforced less strictly. Each setup was trained three times with different random seeds (42, 7 and 123), because luck alone changes the result. That made 14 setups and 42 runs, all on one NVIDIA RTX 3080 graphics card.

## 4. How we score

- **AUROC** (area under the receiver operating characteristic curve): pick one climbable and one non-climbable example at random; AUROC is the chance that the model scores the climbable one higher. 0.5 is guessing and 1.0 is perfect. This is our main score.
- **F1:** for yes/no answers, a balance of *precision* (how many "climbable" answers are right) and *recall* (how many climbable spots are found). Answering "climbable" every time already gives 0.64 on the full test and 0.83 at Horseshoe.
- **Cutoff adjustment** (Platt scaling): a model's raw 0.5 is often a poor dividing line. We reset it using validation data only. This changes F1 but not AUROC.
- **Eight views:** a cliff is equally climbable whichever way it faces. So we score each 3D example eight times, turned in 45° steps with every second view mirrored, and average. We never tilt it, because gravity matters.

**Simple rules to beat.** A network is only useful if it beats easy measurements. We use the steepest slope near the point; how much land rises above the point; wall height alone; and *wall geometry*, a basic formula using the height of the scan, two measures of wall height, and the share of cliff points.

## 5. The experiments

### Experiment 1 (2D) and Experiment 2 (3D)

All scores are AUROC except the last column. Network rows are averages of three runs, except the committee. The best network score in each column is bold.

| Model | Validation | Red River Gorge | Full test | Horseshoe | F1, full test |
|---|---|---|---|---|---|
| *Simple:* steepest slope | .665 | .643 | .654 | .566 | – |
| *Simple:* land rising above the point | .701 | .717 | – | .658 | – |
| *Simple:* wall height alone | .708 | .688 | .686 | .607 | – |
| *Simple:* wall geometry | .684 | .700 | .681 | .586 | .473 |
| 2D slopes, from scratch | .744 | .739 | .738 | .618 | – |
| 2D slopes, ImageNet, all trained | .754 | .718 | .717 | .653 | – |
| 2D slopes, ImageNet, last layer only | .722 | .702 | .703 | .645 | – |
| 2D in-between, from scratch | .725 | .706 | .690 | **.679** | – |
| PointNeXt-S, from scratch | .755 | .710 | .735 | .672 | .628 |
| PointNeXt-S, encoder frozen | .780 | .747 | .747 | .596 | .653 |
| PointNeXt-S, all layers | .781 | .756 | .740 | .574 | .663 |
| PointNeXt-S, gradual | .778 | .759 | .748 | .628 | .630 |
| PointNet++, from scratch | .763 | .720 | .735 | .609 | .625 |
| PointNet++, encoder frozen | .777 | .767 | .749 | .524 | **.709** |
| PointNet++, all layers | .752 | **.790** | .720 | .413 | .677 |
| PointNet++, gradual | .768 | .719 | .724 | .557 | .643 |
| PointNet++ multi-scale, from scratch | .758 | .734 | .754 | .629 | .663 |
| **Committee of 9 networks** | **.789** | .776 | **.772** | .587 | .697 |

The committee averages nine networks: the recipe with the best validation score for each of the three designs, times three seeds. The two in-between versions not shown scored .619 and .674 on the full test.

**What this shows.**

- **2D is a strong, cheap option.** From scratch, 2D matches 3D on the full test (.738 against .735). But it may mostly measure how much land rises above the point: that rule alone ties the all-trained version at both test sites.
- **Pretraining clearly helps PointNeXt-S** on validation, Red River Gorge and the full test, in all three recipes. For PointNet++ it helps consistently only with the encoder frozen; the other two recipes are mixed.
- **Horseshoe is the weak spot, and pretraining makes it worse.** Every pretrained recipe scores below the same design from scratch. The likely reason is height. In Kentucky, climbable walls are much taller than our non-climbable examples (median 29 m against 20 m in training), so networks learn "tall means climbable". At Horseshoe the two are similar (18 m and 15 m). PointNet++ did better there (.670 instead of .609, from scratch) when its final step did not also see a summary of the whole square.
- **Horseshoe scores are very uncertain.** With 70 points, a score can be off by 0.12–0.15 either way, so most differences there could be chance. No yes/no result there beats always answering "climbable".

### Experiment 3: which additions helped, and what breaks the models?

**Imitating other surveys during training.** Scans differ in density and quality, so we randomly altered the 3D training examples: mirroring, turning, resizing by ±15% (including the height values), shifting points by about 4 cm, removing 5–40% of points, using coarser 0.28–0.50 m cubes, cutting out one to three balls of 1–2.5 m radius (as if hidden by trees), and adding slight noise to the point facts.

| Change tested | Result |
|---|---|
| Cutoff adjustment only, on an older PointNeXt-S model | Full-test F1 rose from .359 to .655 with no retraining |
| Survey imitation, PointNet++ from scratch, 3 runs each | Full test .701 to .721 and Horseshoe .650 to .670: in the right direction, but within run-to-run variation |
| Eight views instead of one, 7 models checked | Full-test AUROC rose for 2 and fell for 5 (from −.017 to +.016): no consistent gain |
| Whole-square summary in the final step, plus labels from neighbouring examples | Red River Gorge improved, Horseshoe got worse |
| Two extra facts per point about laser echoes | Red River Gorge .720 to .746, but Horseshoe .609 to .528: not kept |

**Damaging the test scans.** We then altered the test scans in 17 ways without retraining. The most telling results, all for PointNet++, show full-test AUROC / F1 for one trained model each (one view, adjusted cutoff).

| Damage to the test scans | Version 4, scratch | Survey imitation, scratch | Encoder frozen |
|---|---|---|---|
| None | .750 / .668 | .752 / .694 | .770 / .723 |
| 75% of points removed | .711 / .714 | .747 / .707 | .752 / .530 |
| Three times coarser (0.75 m cubes) | .729 / .645 | .743 / .688 | .757 / .696 |
| Six holes of 2 m radius | .732 / .656 | .736 / .673 | .756 / .696 |
| Everything shrunk by 20% | .726 / **.379** | .716 / .594 | .760 / .661 |

The ranking score is fairly stable, usually falling by less than 0.04. The yes/no cutoff is more fragile. The older model failed on shrunken walls because its training resized the shape but not the height values. Resizing both reduced the damage. The encoder-frozen model still loses much of its F1 when 75% of points vanish.

## 6. How we got here, and the mistakes that shaped the project

| Version | What we did | What we learned |
|---|---|---|
| Trial | One area; labels guessed from Mountain Project pins | The idea runs, but pins are too rough to be labels |
| 1 | Many areas; pretraining had a "climbable" class from pins | It called 15% of points climbable; only 0.6% were |
| 2 | Four terrain classes | Forest floor was often labelled as cliff |
| 3 | Added the wall check | Good scores (validation .785) came from a shortcut |
| 4 | One rule for all examples, wider neighbourhoods, new point facts, judged points | Networks seemed no better than simple geometry |
| 4.1 (now) | Same examples; two errors fixed, better training, three runs each | The results in this document |

**The shortcut (version 3).** Climbable examples were labelled only on the lowest 15 m of wall, and the others at any height. The networks learned "low means climbable", a fact about our labelling and not about rock. A basic formula given six numbers about *where the labels were*, and nothing about shape, scored .905 on validation, beating every network. Version 4 therefore uses one rule for all. We repeat this check on each dataset; what remains (.656 on validation) comes mostly from real differences in wall height.

**Too few neighbours (version 3).** The first grouping distance, 0.6 m, often caught only a few real points. Widening it to 1.5 m gave the networks actual shapes to look at.

**Two errors in version 4.** First, the wall-geometry rule accidentally used a marker placed near known routes, which gave away answers. Fixing it lowered its validation score from .760 to .684. Second, pretraining used two facts per point and fine-tuning used four, so the first layer did not fit and was replaced with random numbers. Two recipes then froze it, at least at first. Version 4.1 copies over the parts that match and always lets that layer train. With these fixes and better training, version 4's conclusions, "networks don't beat geometry" and "pretraining doesn't help", no longer hold near the training region.

**One result that did not repeat.** A single version 4 PointNet++ run scored .755 at Horseshoe, the highest there. The three version 4.1 from-scratch runs averaged .609. The training also changed, but one run on 70 points should not be treated as our best result.

## 7. Limits and next steps

- **Labels.** Many gap examples are probably climbable, which confuses training and blurs the Kentucky test. One region also dominates, and only one site was labelled in person. *Next:* collect more on-site points, above all "not climbable" ones, in areas with different rock.
- **Height bias.** *Next:* describe height relative to the local cliffs, not in metres.
- **What the scan can show.** Rock quality and holds may never be visible from the air. *Next:* add aerial photos or geology maps.
- **2D models.** *Next:* smaller images, larger networks, and maps of which cells drive each answer.

The models could help rank cliffs to visit near well-mapped areas, but they are not ready for new regions. A high score never means that rock is safe or legal to climb.

## 8. Where things are

Steps to run everything: `docs/pipeline.md` (scripts in `scripts/`, main code in `crag/`). Examples: `data/finetune/v4/`. Results: `docs/results/v4.1/`, with earlier versions beside it. Exact settings of each 3D run: `config.json` in each folder of `runs/finetune/` (kept on Zachary's computer). 2D code and results: Git branch `dev-yixian`.
