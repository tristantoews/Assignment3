# Imports
from pandas import read_csv, get_dummies
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Getting files
csvFileInput = read_csv("kidney_disease.csv")
labelVectorY = csvFileInput["classification"]
featureMatrixX = csvFileInput.drop(columns=["classification"])

# Cleaning up the feature Matrix so its usable
featureMatrixX = get_dummies(featureMatrixX,drop_first=True)
featureMatrixX = SimpleImputer(strategy="mean").fit_transform(featureMatrixX)

# Create training and testing data for "X" and "Y"
featuresTrain, featuresTest, classificationTrain, classificationTest = train_test_split(featureMatrixX,labelVectorY, test_size=0.3, train_size=0.7, random_state=50)


# Trained model
numberOfNeighbors = 5
knnModelForKidneyDiseaseCSV = KNeighborsClassifier(n_neighbors=numberOfNeighbors)
knnModelForKidneyDiseaseCSV.fit(featuresTrain,classificationTrain)

# Model to predicts the test features
predictedClassification = knnModelForKidneyDiseaseCSV.predict(featuresTest)
# Calculating accuracy, precision, recall score, f1 score
accuracyOfKNNModel = accuracy_score(classificationTest,predictedClassification)
precisionOfKNNModel = precision_score(classificationTest,predictedClassification, average= "macro", zero_division=1.0)
recallScoreOfKNNModel = recall_score(classificationTest,predictedClassification, average = "macro")
f1ScoreOfKNNModel = f1_score(classificationTest,predictedClassification, average = "macro")

# Display the calculated values
print("Accuracy of model:\t\t" + str(accuracyOfKNNModel))
print("Precision of model:\t\t" + str(precisionOfKNNModel))
print("Recall score of model:\t" + str(recallScoreOfKNNModel))
print("F1 score of model:\t\t" + str(f1ScoreOfKNNModel))

# a) True positive means correcly correctly identifying a patient with the disease
# True negative means correctly identifying a healthy patient
# False positive means a healthy patient is wrongly diagnosed with the disease
# False negative means a patient with kidney disease is mistakenly told they are healthy

# b) Just Accuracy alone could be misleading becasue it is enough to represent the models effectiveness however
# when it treats all errors equally even though they should be weighted depending, this means accuracy fails to account
# for class imbalance or the cost of specific errors

# c) If missing a kidney disease case is very serious the most important metric would be the classification metric
# because the whole model is preditcing the classification based on the other variables, without it theres little
# reason to train the data off it

