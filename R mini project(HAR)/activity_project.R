# Set your working directory to the folder where you saved the files
setwd("E:\R mini project(HAR)")

# Load the training and testing datasets
train_data <- read.csv("train.csv")
test_data <- read.csv("test.csv")

# --- Initial Exploration (on the training set) ---

# See the first few rows (it's wide! Let's just look at the first 6 columns)
head(train_data[, 1:6])

# See the last few columns (where the good stuff is!)
# This shows us our 'subject' and 'Activity' columns
head(train_data[, 560:563])

# --- VERY IMPORTANT: Check our Target Variable ---
# Let's see how many samples of each activity we have
table(train_data$Activity)

# --- Check for Missing Values ---
# This line checks every column in the training set for NA values.
# If the sum is 0, our data is 100% complete!
cat("Total NA values in train data:", sum(is.na(train_data)))
cat("\nTotal NA values in test data:", sum(is.na(test_data)))


# --- Preprocessing: Convert 'Activity' to Factor ---
# Convert the 'Activity' column in both sets to a factor.
train_data$Activity <- as.factor(train_data$Activity)
test_data$Activity <- as.factor(test_data$Activity)

# Verify the change. The output for 'Activity' should now say 'Factor w/ 6 levels'.
str(train_data$Activity)

# Install the packages for the tree and for evaluation
# install.packages("rpart")
# install.packages("caret")

# Load the libraries
library(rpart)
library(caret)

# --- Train the Decision Tree Model ---
# We are predicting 'Activity' using all other features (Activity ~ .)
# 'method = "class"' tells rpart we are doing a classification task.
cat("Training the Decision Tree model... This might take a minute.\n")
tree_model <- rpart(Activity ~ ., data = train_data, method = "class")

cat("Model training complete.\n")

# --- Evaluate the Model on the Test Set ---
cat("Making predictions on the test data...\n")
tree_pred <- predict(tree_model, newdata = test_data, type = "class")

# --- Show the Results ---
# We use confusionMatrix() from the 'caret' package.
# It gives us the accuracy, a confusion matrix, and other great stats.
cat("Decision Tree Model Results:\n")
tree_results <- confusionMatrix(tree_pred, test_data$Activity)
print(tree_results)

# Just to see the overall accuracy clearly
cat("\nDecision Tree Overall Accuracy:", tree_results$overall['Accuracy'])


# Install the Random Forest package
install.packages("randomForest")

# Load the library
library(randomForest)

# --- Train the Random Forest Model ---
# This model will take much longer to train (possibly 5-10 minutes)
# We set ntree=100 for a smaller, faster model to start.
cat("Training the Random Forest model... This will take several minutes!\n")
rf_model <- randomForest(Activity ~ ., data = train_data, ntree = 100)

cat("Model training complete.\n")

# --- Evaluate the Model on the Test Set ---
cat("Making predictions on the test data...\n")
rf_pred <- predict(rf_model, newdata = test_data)

# --- Show the Results ---
cat("Random Forest Model Results:\n")
rf_results <- confusionMatrix(rf_pred, test_data$Activity)
print(rf_results)

# Just to see the overall accuracy clearly
cat("\nRandom Forest Overall Accuracy:", rf_results$overall['Accuracy'])


# Install the 'class' package, which contains the knn function
install.packages("class")

# Load the library
library(class)

# --- Prepare Data for KNN ---
# KNN requires data frames/matrices of features only.
# The HAR dataset has 561 features (columns 1 to 561).
train_features <- train_data[, 1:561]
test_features <- test_data[, 1:561]

# We also need separate vectors for our "labels" (the answers).
train_labels <- train_data$Activity
test_labels <- test_data$Activity

# --- Run the KNN Model ---
# We need to pick a 'k' value. A good starting point is
# the square root of the number of training samples (~85).
# We'll use k=85.
# This will take a few minutes as it's a lot of data.
cat("Running the KNN model (k=85)... This will take a few minutes.\n")
knn_pred <- knn(train = train_features, 
                test = test_features, 
                cl = train_labels, 
                k = 85)

cat("KNN model complete.\n")

# --- Show the Results ---
# We can use the same confusionMatrix function from 'caret'
cat("KNN Model Results:\n")
knn_results <- confusionMatrix(knn_pred, test_labels)
print(knn_results)

# Just to see the overall accuracy clearly
cat("\nKNN Overall Accuracy:", knn_results$overall['Accuracy'])
