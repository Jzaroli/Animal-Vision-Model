# A Vision Model for Identifying Plants and Animals
  
Disclaimer: Gemini was used for code generation and debugging. This greatly accelerated my workflow, allowing me to train more models, get better results and improve my analysis.
 
## Project Topic  

The goal was to implement two Convolutational Neural Networks (CNN) for animal and plant detection/classification: YOLO11 for detection and a custom built CNN architecture using PyTorch for classification. 
  
Nine organisms were in scope for this project. The long term intent is to build a production-ready model that can detect close to 40 organisms with a relatively small export size for deployment on a custom mobile application. Here, both architectures were built, tested and iteratively improved to compare performance, training times, model sizes and more.
  
It’s important to note that object detection handles cluttered or off-center subjects, supports multi-label inference and consolidates functionality into a single model. While a dedicated classification model would require less computation and lower latency, making it easier to deploy on a mobile app, it would not align as well with the intended user experience of the app.   

The results indicated that for identifying animals and plants, a lightweight classification model should deliver stronger accuracy while also running efficiently on a mobile device.
  
## Data:
  
Nine datasets were initially selected and forked from the open source RoboFlow library. All datasets are under the CC BY 4.0 License, meaning that the model trained can be used for commercial purposes, as opposed to pure academic purposes.

Zebra: 697 Images
Capybara: 118 Images
Deer: 1133 Images
Turkey: 200 Images
Rose: 627 Images
Sunflower: 140 Images
Squirrel 394 Images
Rhino: 2504 Images
Orangutan : 558 Images
  
Links:  
https://roboflow.com/
https://universe.roboflow.com/zebra-na7su/zebra-vrl1e  
https://universe.roboflow.com/-igj1s/capybara-7vdlj 
https://universe.roboflow.com/seawalk/deer-a9eso 
https://universe.roboflow.com/practicas-preprofesionales 
https://universe.roboflow.com/rose-vsoxt/rose-0m2du 
https://universe.roboflow.com/moko/sunflower-k1rr9 
https://universe.roboflow.com/aaron-deno-ygorv/squirrel-detector-su1y0 
https://universe.roboflow.com/pfe-j1pn0/rhino-yeoqb 
https://universe.roboflow.com/vod7-yosi/orangutan-7h4nn 
  
## EDA:  
  
All datasets and their label-bounding boxes were inspected for quality control. Given the intended user behavior experience for the model/app, datasets with varied subject angles and distances were picked for training.
Example labeled images:

![Alt text](images/zebra.png)
![Alt text](images/rose.png)
![Alt text](images/capybara.png)

  
Roboflow offers a few dozen pre-import, pre-processing options for datasets. Two were selected including applying Auto-Orient which keeps the images right-side up. This is in-line with the intended user-experience. Additionally, images were resized to 640x640 pixels with black edges. A smaller image size improves training times, post-export model size and mobile inference latency without sacrificing detection accuracy. Adding black edges preserves the original aspect ratio of each image, preventing object distortion and keeping edge subjects intact rather than cropping them out.
  
Once the data is imported into the Colab notebook from the different datasets, it is merged, with the images properly mapped. I experimented with increasing the number of images in smaller datasets to match the numbers in larger datasets. My gut tells me that if the numbers were mismatched then the model would overfit to the larger dataset. But on the other hand, if the same images are trained on too many times in a small dataset that’s been multiplied to match the numbers in a larger dataset, then the model could also overfit to those images. I'm still experimenting with this and undecided on the best approach. 
  
For the project, the image numbers were dynamically balanced to the following number of organisms in each class:  
Squirrel was multiplied by 6x (315 -> 1890 images)  
Sunflower was multiplied by 17x (112 -> 1904 images)  
Rose was multiplied by 3x (501 -> 1503 images)  
Turkey was multiplied by 9x (200 -> 1800 images)  
Deer was multiplied by 2x (914 -> 1828 images)  
Capybara was multiplied by 16x (115 -> 1840 images)  
Orangutan was multiplied by 5x (360 -> 1800 images)  
Zebra was multiplied by 4x (421 -> 1684 images)  
  
A 70, 15, 15 training, validation and test split was then conducted where some images were also placed into a “background” bucket. This prevents false positives by teaching “nothingness” and represents less than 10% of the total number of images. 
  
The split numbers are:  
Class background: Total=498 | Train=348 | Val=74 | Test=76  
Squirrel: Total=1890 | Train=1323 | Val=283 | Test=284  
Rhino: Total=1941 | Train=1358 | Val=291 | Test=292  
Sunflower: Total=1904 | Train=1332 | Val=285 | Test=287  
Rose: Total=1503 | Train=1052 | Val=225 | Test=226  
Turkey: Total=1800 | Train=1260 | Val=270 | Test=270  
Deer: Total=1828 | Train=1279 | Val=274 | Test=275  
Capybara: Total=1840 | Train=1288 | Val=276 | Test=276  
Orangutan: Total=1800 | Train=1260 | Val=270 | Test=270  
Zebra: Total=1684 | Train=1178 | Val=252 | Test=254  
  
Note: It came to my attention only after training the models that the train/val/split was completed a step after the dynamic scaling of the number of images, which led to data leakage. While this mistake will be avoided in the future, the below discussion analyses the results as is.
  
## Model Methods:  
  
Six YOLOV11 object detection models were trained spanning 50 to 300 epochs and five Custom CNN objection classification models using Pytorch were trained spanning 50 to 200 epochs. Patience timed out at 186 epochs during the 250 epoch Custom CNN training run. The two following sections offer high level details about the YOLOV11 and PyTorch frameworks.
  
About YOLOv11:   
YOLO11 models can be trained for object detection, segmentation, classification, keypoint detection, and Oriented Bounding Box detection. YOLO11 Nano (yolo11n) was selected for this project to deploy a lightweight, high-performing model on edge hardware within a mobile application. The base model is pretrained on the COCO dataset to detect 80 object classes, providing a strong foundation for transfer learning which should boost model performance and improve training times.
  
Links:   
https://yolov11.com/  
https://cocodataset.org/#home   
  
About PyTorch:  
PyTorch is an open-source deep learning framework for building and training custom neural networks. In this pipeline, torch.nn defines the custom CNN layers, torch.utils.data loads and batches the training, validation and testing data, and torchvision.transforms resizes images and converts them to tensors before training. 
  
About The Custom CNN Architecture:  
The Custom CNN architecture uses nn.Sequential so a first-time PyTorch learner like myself can read the entire forward path from top to bottom without jumping across separate helper methods. 
  
Each of the four stages pairs a 3x3 2d convolution layer with padding = 1 to preserve spatial alignment while extracting visual patterns. Adding BatchNorm2d after every convolution stabilizes gradients and speeds up convergence when training from scratch on a custom dataset. ReLU provides a simple activation function that avoids complex alternatives during this initial test run. 
  
Each layer halves height and width, turning 640x640 inputs into 40x40 feature maps across four layers: so deeper layers gain a wider receptive field while compute drops steadily. Channel counts double progressively from 32 to 64, 128, and 256 to offset spatial shrinkage. Dropout applies the 0.05 regularization rate to discourage over-reliance on specific background channels. 
  
Additionally, AdaptiveAvgPool2d((1, 1)) collapses the 256x40x40 feature map down to 256x1x1, avoiding a massive flattened linear layer that could easily cause out-of-memory errors on Colab. Flatten() then reshapes those 256 pooled features into a clean 1D vector for the final linear classification head. 
  
Finally, defaulting num_classes = 9 matches the merged multi-class dataset while keeping the architecture compact enough for quick experimentation on a Colab GPU. 
  
Links:  
https://docs.pytorch.org/docs/2.15/nn.html   
https://docs.pytorch.org/docs/2.15/data.html  
https://pillow.readthedocs.io/en/stable/reference/Image.html  
https://docs.pytorch.org/vision/main/transforms.html   
  
## Model Training, Results and Analysis:  
  
Multiple YOLO and Custom CNN models were trained on Calob using an L4 GPU. The training times spanned from roughly 0.5 to 8 hours so (hyper) parameter sweeps were limited and comparisons were made based on the number of epochs the models were trained with. Performance metrics like precision, recall, loss, etc were calculated across both validation and test sets.  
  
Note: due to labeling in the metadata of the datasets, the deer class shows up as “rusa” and the orangutan class shows as n02480495.  
  
Performance Metric Definitions:  
Box Loss: Measures how accurately a predicted bounding box overlaps and aligns with the ground-truth box's position and size.  
Class Loss: Measures how accurately the model predicts the object's category label for a detected region.  
DFS Loss: Distribution Focal Loss models bounding-box edges as probability distributions over discrete bins to sharpen localization on blurry or ambiguous boundaries.  
Total Combined Loss = Box Loss + Class Loss + DFS Loss  
Mean Average Precision (mAP50): Computes mean average precision across all classes using a single Intersection over Union (IoU) overlap threshold of 0.50 (50%).  
Mean Average Precision (mAP50-95): Averages mean average precision across ten stricter Intersection over Union (IoU) thresholds from 0.50 to 0.95 in 0.05 steps to reward tighter box alignment.  
  
### YOLO11 Results:  
  
Hyperparameters:  
- data = "/content/merged_dataset/data.yaml"
    - Data import data
- epochs=200
- patience=15
    - If performance stops improving for 15 epochs, it prevents overfitting
- imgsz=640
    - Image training size, in-line with future mobile device use
- workers=2
    - CPU multi-threading to hasten image loading, set to 2 for Colab
- batch=16
    - Safe batch size for Colab GPU, can lower if OOM error
- device=0
    - Using the first GPU
- optimizer='AdamW'
    - AdamW for faster, more stable convergence on small custom datasets.
- dropout=0.05
    - Prevents overfitting on background textures (5% rate). forces the network to learn robust features rather than relying on specific pixel paths. Crucial for small, custom datasets like this one.
- cache=True
    - Cache in RAM for fast epoch times
- project="/content/drive/MyDrive/yolo_runs"
    - Saves directly to my Google drive in case my sessions times out (as it did)
- name="yolo11n_200ep"
    - Example subfolder name inside yolo_runs directory in Google Drive
  
Model Metrics: For individual model results, please contact me.
  
YOLO Model Sizes On Weight Export:  
50 Epoch Model Size: 2.8 MB  
100 Epoch Model Size: 2.8 MB  
150 Epoch Model Size: 2.8 MB  
200 Epoch Model Size: 2.8 MB  
250 Epoch Model Size: 2.8 MB  
300 Epoch Model Size: 2.8 MB  
  
### Custom CNN Results:  
  
Hyperparameters:
- data_dir
    - Data directory for import.
- save_path
    - Path and file name for saved model weights (best model).
- last_save_path
    - Path and file name for latest saved model weights.
- num_classes = 9
    - One class per organism, nine total.
- imgsz = 640
    - Image training size, in-line with future mobile device use.
- batch_size = 16
    - Safe batch size for Colab GPU, can lower if OOM error.
- epoch = 50
    - Number of epochs.
- patience = 15
    - If performance stops improving for 15 epochs, it prevents overfitting.
- lr = 1e-3
    - Learning rate controls how big of a step the AdamW optimizer takes when updating model weights between epochs.
- dropout = 0.05
    - Prevents overfitting on background textures (5% rate). forces the network to learn robust features rather than relying on specific pixel paths. Crucial for small, custom datasets like this one.
  
Model Metrics:   
For individual model results, please contact me.  
  
This run stopped at 186 Epochs due to patience=15 activating. No further models were trained.
  
Custom CNN Model Sizes On Weight Export:  
50 Epoch Model Size: 1.3 MB  
100 Epoch Model Size: 1.4 MB  
150 Epoch Model Size: 1.5 MB  
200 Epoch Model Size: 1.5 MB  
  
## Discussion and Conclusion:
  
Note: It came to my attention only after training the models that the train/val/split was completed a step after the dynamic scaling of the number of images, which led to data leakage. While this mistake will be avoided in the future, the following discussion analyses the results as is.
  
### YOLO Model Discussion:  

![Alt text](images/yolo_loss.png)
  
Across the six epochs, total validation loss drops from 3.09 to 2.45 and total test loss drops steadily from 2.94 to 2.16, showing learning for the object detection task. Test loss decreases consistently, moving through 2.64, 2.47, 2.40 and 2.29 before reaching 2.16. This indicates solid generalization on unseen test data without signs of overfitting. 
  
Validation loss falls sharply early on to 2.41 at the third checkpoint before spiking to 2.69 at the fourth checkpoint and leveling off around 2.47 and 2.45. The 2.69 bump on suggests mild sensitivity to something like batch variation, augmentation or learning-rate shifts during training rather than a collapse in overall model performance. 
  
Next let’s look at component losses and detection metrics to confirm.

![Alt text](images/yolo_box_loss.png)
![Alt text](images/yolo_class_loss.png)
![Alt text](images/yolo_df_loss.png)
![Alt text](images/yolo_map50.png)
![Alt text](images/yolo_map95.png)
  
Bounding-box and distribution focal losses drop steadily on both validation and test sets, showing that bounding-box localization improves consistently across all six epoch thresholds. Test classification loss falls smoothly from 0.65 to 0.41, while validation classification loss jumps to 0.73 and stays around 0.70 to 0.73 through the end. 

Despite that validation class-loss bump, mAP50 climbs from 0.89 to 0.96 on both splits and mAP50-95 rises from 0.64 to 0.80 on validation and 0.79 on test, showing continued learning from the model.

Overall localization and detection accuracy keep improving, so the elevated cls_loss_val likely reflects validation label noise rather than broken learning. We could look at per class error. In the future it would be good to have per class loss metrics to understand which ones are responsible for the spikes.
  
### Custom CNN Model Discussion:  

![Alt text](images/custom_cnn_loss.png)
  
Across the four epochs, validation loss drops sharply from 1.27 to 0.23 and test loss drops from 1.26 to 0.29, showing rapid early learning by the CNN classifier. Both curves fell steeply between 50 and 100 epochs, reaching 0.29 on validation and 0.28 on test, indicating that the core class patterns are learned quickly. 
  
At 150 epochs, both losses rise slightly to 0.34 on validation and 0.41 on test before recovering at 200 epochs to 0.23 and 0.29. Because validation and test loss track closely at every checkpoint without a widening gap, the model generalizes consistently rather than memorizes the data. 
  
Checking per-class precision, recall and F1-score at 100 epochs will verify whether the lowest overall loss also balances performance across all nine classes. Note: in the future it would be wise to train models with epoch values closer to 100 and then a batch of models at or past 200 epochs.
  
100 Epoch Model Test Results:  
  
![Alt text](images/custom_cnn_best_test_results.png)
  
We see that most classes at 100 epochs, have F1 scores above 0.9 but Squirrel and Rhino have F1 scores below 0.8. This could be due to the complexity of certain features in the data, background noise in the images, uniformity in rhino features, etc. It would be something to look closer to in future work. For a production pipeline, having precision, recall and F1 scores above 0.95 would be ideal for all of the classes.
  
### Model Comparisons:

YOLO Model sizes were all 2.8MB with the custom CNN model being 1.5MB at its largest. Both sizes are negligible and are small enough to include in a mobile app. 
  
Loss cannot be compared between an objection detection and an objection classification model because they measure different things. However, we can compare F1 scores.  

![Alt text](images/comparison.png)
  
The YOLO test F1-score rises from 0.87 to a peak of 0.94 at 200 epochs before finishing at 0.93, showing consistent high performance across the board. By contrast, the custom CNN starts lower at 0.64 but jumps sharply to 0.91 at the second checkpoint. It then climbs to 0.92 and 0.93 across its remaining steps. The YOLO model’s pre-trained weights and the transfer learning they provide significantly boost performance at lower epochs. 
  
Both models reach the exact same final test F1-score of 0.93. Because YOLO evaluates object detection while the custom CNN evaluates image-level classification, matching F1-scores still reflect different underlying task demands that should be interpreted alongside task-specific metrics like per-class scores. 
  
Per class scores are presented below. The best custom CNN model at 100 epochs and the best YOLO model at 200 epochs were selected for this analysis based on their F1 scores.
  
![Alt text](images/yolo_best_test_results.png)
![Alt text](images/custom_cnn_best_test_results.png)
  
Interestingly, the custom classification model achieves stronger overall precision, recall, and F1 scores, suggesting that further tuning of this lightweight architecture could pay off for a production pipeline. However, resolving the weaker performance on the squirrel and rhino classes remains essential before deployment, as the YOLO detector maintains more consistency across all individual classes.
  
Additionally, comparing the two shows that COCO pretraining accelerates early-epoch performance, whereas training the custom CNN from scratch eventually reaches the same final result.
  
### Conclusion:
  
The two approaches seem promising for the intents and purposes of building an edge inference model that runs on a mobile device even; even with the results being skewed by the data leakage problem. In the future, I will fix the leakage problem and as a baseline, train 100 epoch models to compare results.
  
Overall, the project allowed me to train my first object detection and classification CNNs, learning more about their architecture, hyperparameters and performance metrics. I also learned more about working with Colab.
