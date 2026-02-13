# Imports
from pandas import read_csv, get_dummies, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


csvFileInput = read_csv("kidney_disease.csv")
labelVectorY = csvFileInput["classification"]
featureMatrixX = csvFileInput.drop(columns=["classification"])

# cleaning up the feature Matrix so its usable
# sources:
#   get_dummies - https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html
#   SimpleImputer - https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
featureMatrixX = get_dummies(featureMatrixX,drop_first=True)    # changes the categorical variables into binary so the sklearn.metric methods can actually work with the function
featureMatrixX = SimpleImputer(strategy="mean").fit_transform(featureMatrixX)  # to replace missing values with mean (of full column)

# create training and testing data for "X" and "Y"
featuresTrain, featuresTest, classificationTrain, classificationTest = train_test_split(featureMatrixX,labelVectorY, test_size=0.3, train_size=0.7, random_state=50)

# getting the trained model
numberOfNeighbors = 5
knnModelForKidneyDiseaseCSV = KNeighborsClassifier(n_neighbors=numberOfNeighbors)
knnModelForKidneyDiseaseCSV.fit(featuresTrain,classificationTrain)

# use the model to predict the test  features
predictedClassification = knnModelForKidneyDiseaseCSV.predict(featuresTest)
# calculate the, accuracy, precision, recall score, and f1 score
accuracy = accuracy_score(classificationTest,predictedClassification)
precision = precision_score(classificationTest,predictedClassification, average= "macro", zero_division=1.0)
recallScore = recall_score(classificationTest,predictedClassification, average = "macro")
f1Score = f1_score(classificationTest,predictedClassification, average = "macro")




# Actual question 5 stuff

# Initialize lists
listOfNumberOfNeighbors = [1,3,5,7,9]
listOfAccuracyValuesOfKNNModel      = []
listOfPrecisionValuesOfKNNModel     = []
listOfRecallScoreValuesOfKNNModel   = []
listOfF1ScoreValuesOfKNNModel       = []

greatestTestAccuracyValueIndex = 0

# Go through values of k value list
# Creating their corr Accuracy, Precision, Recall Score, and F1 Score values
for numberOfNeighbors in listOfNumberOfNeighbors:
    knnModelForKidneyDiseaseCSV = KNeighborsClassifier(n_neighbors=numberOfNeighbors)
    knnModelForKidneyDiseaseCSV.fit(featuresTrain,classificationTrain)

    # Use the model to predict the test  features
    predictedClassification = knnModelForKidneyDiseaseCSV.predict(featuresTest)
    # Calculating accuracy, precision, recall score, f1 score
    accuracyOfKNNModel = accuracy_score(classificationTest,predictedClassification)
    precisionOfKNNModel = precision_score(classificationTest,predictedClassification, average= "macro", zero_division=1.0)
    recallScoreOfKNNModel = recall_score(classificationTest,predictedClassification, average = "macro")
    f1ScoreOfKNNModel = f1_score(classificationTest,predictedClassification, average = "macro")

    # Add the values to the list
    listOfAccuracyValuesOfKNNModel.append(accuracyOfKNNModel)
    listOfPrecisionValuesOfKNNModel.append(precisionOfKNNModel)
    listOfRecallScoreValuesOfKNNModel.append(recallScoreOfKNNModel)
    listOfF1ScoreValuesOfKNNModel.append(f1ScoreOfKNNModel)

    if listOfAccuracyValuesOfKNNModel[greatestTestAccuracyValueIndex] < accuracyOfKNNModel:
        greatestTestAccuracyValueIndex = len(listOfAccuracyValuesOfKNNModel) - 1


# Print to check if it works
# for indexOfCurrentListElement in range(len(listOfNumberOfNeighbors)):
#     print("[K value: " + str(listOfNumberOfNeighbors[indexOfCurrentListElement]) +"]\n"
#     "\t\t\tAccuracy: " + str(listOfAccuracyValuesOfKNNModel[indexOfCurrentListElement]) + "\n"
#     "\t\t\tPrecision: " + str(listOfPrecisionValuesOfKNNModel[indexOfCurrentListElement]) + "\n"
#     "\t\t\tRecall Score: " + str(listOfRecallScoreValuesOfKNNModel[indexOfCurrentListElement]) + "\n"
#     "\t\t\tF1 Score: " + str(listOfF1ScoreValuesOfKNNModel[indexOfCurrentListElement]))


# a) Changing k effects the model behaviour because the parameter k determines how many neighbors decide
# on the classification of a new data point

# b) Very small values of k may cause overfitting because when k=1 (or other very small values), the model is
# essentially memorizing the training data

# c) Very large values of k may cause underfitting because When k is very large (k approaches the total number of samples)
# the model becomes lazy