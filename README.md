# dis-final-project
How to run Everything:

Model Definitions:
Baselines:

SingleLabelModel:
Find the class definition at models/baselines/SingleLabelModel.py

    This is the baseline model where each artwork is labeled with the majority emotion

MultiLabelModel:
Find the class definition at models/baselines/MultiLabelModel.py

    This is the baseline model where each artwork is labeled with a vector representing the proportion of people that voted the associated emotion for that piece

TransferMultiLabelModel:
Find the class definition at models/baselines/TransferMultiLabelModel

    This has the same task as the MultiLabelModel except we are using ResNet as a feature extractor and using transfer learning in hopes of improving the performance

FineTunedTransferMultiLabelModel:
Find the class definition at models/baselines/FineTunedTransferMultiLabelModel

    This is the same as TransferMultiLabelModel except instead of using ResNet as a feature extractor, we are fine-tuning it by unfreezing either the last stage or last 2 stages

LatentSpaceModel:
Find the class definition at models/latentSpaceModel/latentSpaceModel.py

How blog_figures are generated
figure 1:
figure 2:
figure 3:
figure 4: