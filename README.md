# dis-final-project
Blog post link: https://medium.com/@sahli_52774/a-machine-learning-based-approach-to-abstract-art-discovery-dd39542bed42?postPublishedType=initial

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

Evaluate the models
7. Run python -m testing.analyze_results to evaluate one model (set PREDICTION_PATH in the file to its predictions file)
8. Run python -m testing.compare_models to compare the models on the test paintings (set PREDICTION_PATHS in the file to their predictions files)

Make the search data
The best models are already saved in model/savedModels/bestModels (see the Git LFS note at the top)
9. Run python -m testing.generateSearchData to make the search data for the ArtEmis test paintings
10. Run python -m testing.generateSMKSearchData to download the SMK paintings and make their search data. This has to run after step 9

Run the search engine
11. Run python -m backend.searchServer to start the backend
12. In a second terminal run cd frontend && npm install 
13. npm run dev to start the frontend
14. Finally go to http://localhost:3000 and start entering prompts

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

Figures 3 and 4:
These both come from testing/compare_models.py. It loads each saved model listed in PREDICTION_PATHS, predicts the emotions for the held-out test paintings, and scores every model on the same artworks. Train the baselines and the latent space model first (steps 5 and 6), then run python -m testing.compare_models

figure 3 (figure-3-Model_Accuracy_Comparison.png):
Bar chart of each model's tie-aware accuracy on the test paintings, with the Training average and Random baselines as dotted and dashed lines. The accuracy is computed by artwork_metrics in testing/analyze_results.py, the baselines by baseline_scores in testing/compare_models.py, and the plot is drawn by plot_metric in testing/compare_models.py. It is saved to results/comparisons/metrics/tie_aware_accuracy_test.png

figure 4 (figure-4-Evaluating_Search.png):
Evaluates how well each model works as a search engine. For each of the 8 emotions (not "something else"), the paintings are sorted by the model's predicted value for that emotion, and the bar shows the average share of people who voted that emotion for the top 100 paintings. The Mean group averages the 8 emotions. Random (dashed) and Max possible (solid) lines are shown for each emotion. The scores are computed by compare_retrieval in testing/compare_models.py (using emotion_retrieval in testing/analyze_results.py) and plotted by plot_retrieval. It is saved to results/comparisons/retrieval_comparison_k100_test.png

figure 5 (figure-5-Best_LatentSpaceModel_Loss_Curve.png):
The training and validation loss curve of the best latent space model. This is generated during training: trainLatentModel in utils.py calls plotHistory (also in utils.py) at the end of training, which saves a loss, contrastive_loss and emotion_loss plot to results/. Run python -m training.latentSpaceTraining (step 6) to make it

figure 6 (figure-6-LatentSpaceModel_Sweep.png):
Heatmap of the validation contrastive loss of the latent space model for every learning rate x emotion loss weight combination (contrastive temperature 0.07, emotion temperature 0.1). Each cell is the validation contrastive loss at the epoch with the lowest validation loss.

1. Train one latent space model for each of the 9 combinations of learning rate (0.0005, 0.001, 0.002) and emotion loss weight (0.15, 0.25, 0.4) using Stage 1 of training/latentSpaceTraining.py. In that file set lr and emotionLossWeight to each combination and keep the other settings as they are (contrastive temperature 0.07, emotion temperature 0.1, batch size 32, 30 epochs, latent space dimension 256). Stage 2 (fine-tuning) is not needed for the sweep. Then run python -m training.latentSpaceTraining. Each run saves a history.pkl file to results/
2. Move those history.pkl files into results/LatentSpace_Models
3. Run python -m testing.latent_sweep_heatmap. The heatmap is drawn by plot_heatmap in testing/latent_sweep_heatmap.py and saved to results/latentSweep/latentSpaceModelv1_c0.07_e0.1_contrastive_loss.png

figure 7: On the frontend use the wikiart for the CNN and select Digust, fear, amusement, and sadness

figure 8: On the frontend use the SMK Art for the CNN and select Digust, fear, amusement, and sadness

figure 9: On the frontend use the wikiart for the latent Space Model and search nightmare, cold, chaos, and uncanny

figure 10: On the frontend use the SMK Art for the latent Space Model and search warm, freezing, pretty, and religion
