# dis-final-project
Before cloning, install Git LFS (https://git-lfs.com) and run git lfs install. The best models in model/savedModels/bestModels are stored with Git LFS, so without it you only get small placeholder files instead of the models. If you already cloned without it, run git lfs pull

How to run Everything:

Download the data
1. Download the ArtEmis dataset from https://www.artemisdataset.org and unzip it into data/artemis_v0
2. Download the ArtEmis v2 dataset from https://www.artemisdataset-v2.org and put Contrastive.csv into data/artemis_v2
3. Download the WikiArt paintings from https://drive.google.com/file/d/1vTChp3nU5GQeLkPwotrybpUGUXj12BTK/view and unzip them into data/wikiart

Process the data
4. Run python -m data_processing.image_data_reformatting to sort the paintings into folders by first letter (The rest of data processing is done before training automatically)

Train the models
5. Run python -m training.baselinetraining to train the baseline models
6. Run python -m training.latentSpaceTraining to train the latent space model
The models are saved to model/savedModels and their results to results

Make the search data
The best models are already saved in model/savedModels/bestModels (see the Git LFS note at the top)
7. Run python -m testing.generateSearchData to make the search data for the ArtEmis test paintings
8. Run python -m testing.generateSMKSearchData to download the SMK paintings and make their search data. This has to run after step 7

Run the search engine
9. Run python -m backend.searchServer to start the backend
10. In a second terminal run cd frontend && npm install 
11. npm run dev to start the frontend
12. Finally go to http://localhost:3000 and start entering prompts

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

    This model puts paintings and text into the same latent space so paintings can be searched with any phrase. It uses ResNet50 for the images and MiniLM for the text, both frozen with a small trainable layer on top. It is trained with 2 losses. The contrastive loss pulls each painting close to the explanations people wrote about it. The emotion loss pulls each painting close to "This painting evokes a feeling of (emotion)" based on how many people picked that emotion

How blog_figures are generated
figure 1: Borrowed from Achlioptas et al., 2021: https://ieeexplore.ieee.org/document/9577962/
figure 2: Run python -m results.data_generation to get the two graphics for the ArtEmis v1.0 + ArtEmis v2.0 dataset, and rerun the script after changing the `contrastive_path` variable in /results/data_generation.py to `str(DIRECTORY) + "/data/artemis_v2/Contrastive.csv"`
figure 3:
figure 4: