#importing python classes and packages
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import numpy as np
import p
andas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt #use to visualize dataset vallues
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn import metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')
#loading and displaying customer churn dataset
dataset = pd.read_csv("Dataset/Customer_Data.csv")
labels = np.unique(dataset['Customer_Status'])
dataset
#describing dataset numeric values in terms of min, max, mean etc
dataset.describe(exclude="object")
#describing categorical data
dataset.describe(include="object")
#finding and displaying count of missing or null values
dataset.isnull().sum()
#describe and plotting graph of customers with multiple lines
dataset.groupby("Multiple_Lines").size().plot.pie(autopct='%.0f%%', figsize=(4, 4))
plt.title("Customers with MultipleLines")
plt.show()
#distribution of genders with InternetService
gender_internet = dataset.groupby(['Internet_Service','Gender']).size().reset_index()
gender_internet = gender_internet.rename(columns={0: 'Count'})
plt.figure(figsize=(4, 3))
sns.barplot(x='Internet_Service',y='Count',hue='Gender',data=gender_internet)
plt.title("Gender with Internet services Graph")
plt.show()
#Gender with and without churned
gender_churn = dataset.groupby(['Gender','Customer_Status']).size().reset_index()
gender_churn = gender_churn.rename(columns={0: 'Count'})
plt.figure(figsize=(4, 3))
sns.barplot(x='Gender',y='Count',hue='Customer_Status',data=gender_churn)
plt.title("Gender Based Churned Graph")
plt.show()
#distribution graph of monthly charges
plt.figure(figsize=(6, 3))
sns.distplot(dataset['Monthly_Charge'], bins = 15) 
plt.title("Distribution of Monthly Charges Graph")
plt.show()
#Statewise connection graph
data = dataset.groupby(["State"]).size().sort_values(ascending=False).reset_index(name='Count')
plt.figure(figsize=(6, 3))
sns.lineplot(data=data, x="State", y="Count")
plt.xticks(rotation=70)
plt.title("State Wise Connections")
plt.show()
#Connection with and without phone service
crime = dataset.groupby(["Phone_Service"]).size().reset_index(name='Count') 
plt.figure(figsize=(4, 3))
sns.barplot(data=crime, x='Phone_Service', y='Count')
plt.xticks(rotation="80")
plt.title("With & Without Phone Service Graph")
plt.show()
#Pre-process the data by converting categorical variables to numerical variables, and replacing missing values with mean.
dataset.drop(['Customer_ID'], axis = 1,inplace=True)
label_encoder = []
columns = dataset.columns
types = dataset.dtypes.values
for i in range(len(types)):
    name = types[i]
    if name == 'object': #finding column with object type
        le = LabelEncoder()
        dataset[columns[i]] = pd.Series(le.fit_transform(dataset[columns[i]].astype(str)))#encode all str columns to numeric
        label_encoder.append([columns[i], le])
dataset.fillna(dataset.mean(), inplace = True)
print("Dataset After Categorical Conversion")
dataset
#dataset normalizing using standard Scaler
Y = dataset['Customer_Status'].ravel()
dataset.drop(['Customer_Status'], axis = 1,inplace=True)
X = dataset.values
sc = StandardScaler()
X = sc.fit_transform(X)
print("Normalized Data = "+str(X))
#split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
print("Train & Test Dataset Split")
print("Total records found in dataset = "+str(X.shape[0]))
print("Total features found in dataset= "+str(X.shape[1]))
print("80% records used to train Neural Network : "+str(X_train.shape[0]))
print("20% records features used to test Neural Network : "+str(X_test.shape[0]))
#define global variables to save accuracy and other metrics
accuracy = []
precision = []
recall = []
fscore = []
#function to calculate all metrics
def calculateMetrics(algorithm, testY, predict):
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    print(algorithm+" Accuracy  : "+str(a))
    print(algorithm+" Precision : "+str(p))
    print(algorithm+" Recall    : "+str(r))
    print(algorithm+" FSCORE    : "+str(f))
    conf_matrix = confusion_matrix(testY, predict)
    plt.figure(figsize=(6, 3))
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.show()
    #training Random Forest algorithm on 80% training data
rf_cls = RandomForestClassifier()
rf_cls.fit(X_train, y_train)
#performing prediction on 20% test data
predict = rf_cls.predict(X_test)
#call this function to calculate accuracy and other metrics
calculateMetrics("Random Forest", y_test, predict)
#training LogisticRegression algorithm on 80% training data
lr_cls = LogisticRegression()
lr_cls.fit(X_train, y_train)
#performing prediction on 20% test data
predict = lr_cls.predict(X_test)
#call this function to calculate accuracy and other metrics
calculateMetrics("Logistic Regression", y_test, predict)
#training LogisticRegression algorithm on 80% training data
mlp_cls = MLPClassifier()
mlp_cls.fit(X_train, y_train)
#performing prediction on 20% test data
predict = mlp_cls.predict(X_test)
#call this function to calculate accuracy and other metrics
calculateMetrics("Perceptron Neural Network", y_test, predict)
#plot all algorithm performance in tabukar format
df = pd.DataFrame([['Random Forest','Accuracy',accuracy[0]],['Random Forest','Precision',precision[0]],['Random Forest','Recall',recall[0]],['Random Forest','FSCORE',fscore[0]],
                   ['Logistic Regression','Accuracy',accuracy[1]],['Logistic Regression','Precision',precision[1]],['Logistic Regression','Recall',recall[1]],['Logistic Regression','FSCORE',fscore[1]],
                   ['Neural Network','Accuracy',accuracy[2]],['Neural Network','Precision',precision[2]],['Neural Network','Recall',recall[2]],['Neural Network','FSCORE',fscore[2]],
                  ],columns=['Parameters','Algorithms','Value'])
df.pivot("Parameters", "Algorithms", "Value").plot(kind='bar', figsize=(8, 3))
plt.title("All Algorithms Performance Graph")
plt.show()
#display all algorithm performnace
algorithms = ['Random Forest', 'Logistic Regression', 'Neural Network']
data = []
for i in range(len(accuracy)):
    data.append([algorithms[i], accuracy[i], precision[i], recall[i], fscore[i]])
data = pd.DataFrame(data, columns=['Algorithm Name', 'Accuracy', 'Precision', 'Recall', 'FSCORE'])
data
