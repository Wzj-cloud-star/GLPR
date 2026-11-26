# GLPR Fusion

Code for the gait classification experiments reported in our paper.

The video branch pairs a layer 4 global state descriptor with a layer 3
lower body temporal difference descriptor from a frozen R(2+1)D-18.
A mixed kernel SVM combines the two descriptors. Pose statistics are
classified with an RBF SVM and ExtraTrees. The initial scores are refined
by a regularized 48 parameter residual head.

## Source files

The main scripts are in experiments:

- extract_pose_mp_v1.py extracts pose trajectories.
- prepare_gl_temporal_v1.py prepares the video clips and global features.
- local_multistage_inner_v1.py extracts local features and forms the descriptors.
- train_weighted_kernel_fusion_v1.py fits the mixed kernel video classifier.
- train_pose_motion_mkl_v1.py computes pose statistics.
- train_score_fusion_v1.py trains pose classifiers and initial score fusion.
- train_residual_score_fusion_v1.py fits the residual head.
- train_final_model_ablation_v1.py runs component comparisons.
- train_fast_baselines_v1.py runs standard classifier comparisons.
- make_paper_figures_sci.py generates figures from saved predictions.

Other scripts in experiments supply imported functions and the original
development splits. The upstream directory holds the video preprocessing
modules used by the original feature extractor.

## Data

Clinical videos and subject level data are not distributed in this repository.
The authorized local dataset must supply metadata, dataset, splits and
intermediate runs directories at the repository root. The original
preprocessing code also reads data from Parkinson_Gait_Second. When the
two project directories are stored elsewhere, set GLPR_CODE_ROOT to their
common parent. Set GLPR_PROJECT_ROOT if the authorized data and the
repository are in different directories. The downstream programs use the
current working directory as their project root.

Install requirements.txt in a compatible Python environment. The video
model uses torchvision's Kinetics-400
R(2+1)D-18 weights. The pose code obtains the MediaPipe Pose Landmarker
Full model.

After preparing the input features and development splits, run these
programs from the repository root:

    python -u experiments/train_weighted_kernel_fusion_v1.py
    python -u experiments/train_pose_motion_mkl_v1.py
    python -u experiments/train_score_fusion_v1.py
    python -u experiments/train_residual_score_fusion_v1.py
    python -u experiments/train_final_model_ablation_v1.py
    python -u experiments/train_fast_baselines_v1.py
    python -u experiments/make_paper_figures_sci.py --project-root .

The original evaluation used 220 subjects in three groups: normal (42),
mild (80) and severe (98). It used three repeated subject level five fold
partitions. The full model reached 76.67% mean accuracy and
75.82% mean macro F1 on that cohort. Source hash checks in the original
workflow can require regeneration of intermediate runs after code changes.
