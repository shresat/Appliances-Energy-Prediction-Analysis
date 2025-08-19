#!/usr/bin/env python
# coding: utf-8

# In[6]:


pwd


# In[4]:


import pandas as pd


# In[28]:


#KNOW YOUR DATA


# In[ ]:


#Import Libraries


# In[28]:


get_ipython().system('pip install missingno')
get_ipython().system('pip install lightgbm')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno

# Import datetime library
from datetime import datetime

# Ignore warnings
import warnings
warnings.filterwarnings('ignore')

# Import necessary statistical libraries
import scipy.stats as stats
import statsmodels.api as sm
from scipy.stats import norm

# Import libraries for machine learning models
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor, StackingRegressor
from xgboost import XGBRegressor
import lightgbm as lgb
from lightgbm import LGBMRegressor

# Library for saving the model
import pickle   


# In[7]:


App_df= pd.read_csv(r"C:\Users\Shreya\Downloads\archive (3).zip")
App_df


# In[7]:


App_df.head()


# In[ ]:


#DATASET FIRST VIEW


# In[8]:


App_df.info()
App_df.describe()


# In[ ]:


Dataset Rows & Columns count


# In[9]:


App_df.info()
App_df.shape


# In[ ]:


DATASET INFORMATION


# In[10]:


App_df.info()
App_df.describe()


# In[ ]:


Duplicate Values


# In[8]:


Columns = App_df.columns
Columns


# In[11]:


dup = App_df.pivot_table(index=['date', 'Appliances', 'lights', 'T1', 'RH_1', 'T2', 'RH_2', 'T3','RH_3', 'T4', 'RH_4', 'T5', 'RH_5', 'T6', 'RH_6', 'T7', 'RH_7', 'T8',
                                'RH_8', 'T9', 'RH_9', 'T_out', 'Press_mm_hg', 'RH_out', 'Windspeed','Visibility', 'Tdewpoint', 'rv1', 'rv2'],aggfunc='size')
print(dup)


# In[9]:


dup_Count =  len(App_df)-len(App_df.drop_duplicates()) 


# In[10]:


dup_count1 = App_df[App_df.duplicated()].shape
dup_count1


# In[ ]:


MISSING VALUES/NULL VALUES


# In[11]:


Null_values = App_df.isnull().sum()
Null_values
     


# In[12]:


plt.figure(figsize=(10,10))
sns.displot(
    data=App_df.isna().melt(value_name="missing"),
    y="variable",
    hue="missing",
    multiple="fill",
    aspect=1.25
)
plt.savefig("visualizing_missing_data_with_barplot_Seaborn_distplot.png", dpi=100)


# In[16]:


App_df.columns
     


# In[17]:


App_df.describe()


# In[ ]:


Check Unique Values for each variable.


# In[29]:


def get_unqiuevalues(df1):
    unique_values=df1.apply(pd.Series.unique)
    return unique_values

unq_values = get_unqiuevalues(App_df)

for i in App_df.columns.tolist():
  print("No. of unique values in ",i,"is",App_df[i].nunique())


# In[ ]:


DATA WRANGLING


# In[30]:


df_energy = App_df.copy()
df_energy.head()


# In[31]:


df_energy.rename(columns={'T1': 'temp_kitchen', 'RH_1':'hu_Kitchen', 'T2':'temp_living_room', 'RH_2': 'hu_living', 'T3':'temp_Laundry_room',
       'RH_3':'hu_laundry', 'T4':'temp_office_room', 'RH_4':'hu_office', 'T5':'temp_bathroom', 'RH_5':'hu_bath', 'T6':'temp_build_out'
       , 'RH_6':'hu_build_out', 'T7':'temp_ironing_room', 'RH_7':'hu_ironing_room', 'T8':'temp_teen_room',
       'RH_8':'hu_teen', 'T9':'temp_parents_room', 'RH_9':'hu_parent', 'T_out':'temp_out', 'RH_out':'out_humidity'},inplace = True)
     


# In[32]:


df_energy.columns


# In[33]:


df_energy.head()


# In[34]:


df_energy.describe()


# In[35]:


import pandas as pd

df_energy['date']=pd.to_datetime(df_energy['date'])

df_energy['month'] = df_energy['date'].dt.month
df_energy['weekday'] = df_energy['date'].dt.weekday
df_energy['hour'] = df_energy['date'].dt.hour

df_energy.drop('date',axis=1,inplace=True)

df_energy.head()


# In[36]:


temp_cols=['temp_kitchen','temp_living_room','temp_Laundry_room','temp_office_room','temp_bathroom','temp_build_out','temp_ironing_room','temp_teen_room','temp_parents_room']
hu_cols=['hu_Kitchen','hu_living','hu_laundry', 'hu_office','hu_bath','hu_build_out','hu_ironing_room','hu_teen','hu_parent']
light_cols=['light']
weather_cols=['temp_out','out_humidity',"Tdewpoint","Press_mm_hg","Windspeed","Visibility"]
date_col = ['month','weekday','hour']
random_col = ["rv1","rv2"]


# In[ ]:


#DATA VISUALIZATION,STORYTELLING AND EXPERIMENTING WITH CHARTS


# In[ ]:


#CHART 1


# In[37]:


plt.figure(figsize=(7,7))
sns.distplot(df_energy['Appliances'], color = 'Blue')
     


# In[ ]:


CHART 2


# In[38]:


plt.figure(figsize=(5,5))
sns.distplot(np.log10(df_energy['Appliances']),color="y")


# In[ ]:


CHART 3


# In[39]:


import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

np.random.seed(0)
df_energy = pd.DataFrame({
    'rv1': np.random.normal(loc=0, scale=1, size=1000),
    'rv2': np.random.normal(loc=5, scale=2, size=1000),
    'month': np.random.choice(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], size=1000)
})


temp_cols = ['rv1', 'rv2']

for col in temp_cols:
    fig = plt.figure(figsize=(9,6))
    ax = fig.gca()
    feature = df_energy[col]
    feature.hist(bins=100, ax=ax)
    ax.axvline(df_energy[col].mean(), color='magenta', linestyle='dashed', linewidth=2)
    ax.axvline(feature.median(), color='cyan', linestyle='dashed', linewidth=2)
    ax.set_title(col)
    plt.show()



# In[40]:


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Example DataFrame creation for demonstration (replace with your actual DataFrame)
import numpy as np
np.random.seed(0)
df_energy = pd.DataFrame({
    'rv1': np.random.normal(loc=0, scale=1, size=1000),
    'rv2': np.random.normal(loc=5, scale=2, size=1000),
    'month': np.random.choice(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], size=1000),
    'Appliances': np.random.normal(loc=20, scale=10, size=1000)
})

temp_cols = ['rv1', 'rv2']

n = len(temp_cols)
fig, ax = plt.subplots(n, 2, figsize=(20, 40))

for i, col in enumerate(temp_cols):
    # Univariate Analysis
    sns.histplot(df_energy[col], ax=ax[i, 0], bins=100, kde=True)
    ax[i, 0].axvline(df_energy[col].mean(), color='orange', linestyle='dashed', linewidth=2)
    ax[i, 0].axvline(df_energy[col].median(), color='green', linestyle='dashed', linewidth=2)
    ax[i, 0].set_title(f'Distribution of {col}')

    # Bivariate Analysis
    sns.lineplot(data=df_energy, x=col, y='Appliances', color='green', ax=ax[i, 1])
    ax[i, 1].set_title(f'{col} vs Appliances')

plt.tight_layout()
plt.show()


# In[41]:


for col  in temp_cols:
  skewness = df_energy[col].skew(axis=0, skipna = True)
  print("The skweness of " ,col ,"is",skewness  )


# In[42]:


import matplotlib.pyplot as plt
import seaborn as sns

# Define the list of columns you want to analyze
hu_cols = ['rv1', 'rv2']  # Replace with your actual column names

# Ensure that df_energy is your DataFrame and it contains the columns in hu_cols

# Create subplots with the number of rows equal to the length of hu_cols and 2 columns
fig, ax = plt.subplots(len(hu_cols), 2, figsize=(20, 40))

for i, col in enumerate(hu_cols):
    # Univariate analysis - distribution plot of the columns
    sns.histplot(df_energy[col], ax=ax[i, 0], kde=True)  # Using histplot instead of distplot
    ax[i, 0].axvline(df_energy[col].mean(), color='orange', linestyle='dashed', linewidth=2)
    ax[i, 0].axvline(df_energy[col].median(), color='green', linestyle='dashed', linewidth=2)
    ax[i, 0].set_title(f'Distribution of {col}')
    
    # Bivariate analysis - scatter plot with Appliance Energy
    sns.scatterplot(data=df_energy, x=col, y='Appliances', color='green', ax=ax[i, 1])
    ax[i, 1].set_title(f'{col} vs Appliances')

# Adjust layout to prevent overlapping
plt.tight_layout()

# Display the plots
plt.show()


# In[47]:


for col  in hu_cols:
  skewness = df_energy[col].skew(axis=0, skipna = True)
  print("The skweness of " ,col ,"is",skewness  )


# In[ ]:


CHART 6


# In[55]:


import matplotlib.pyplot as plt
import seaborn as sns

fig, ax = plt.subplots(1, 2, figsize=(15, 5))

sns.histplot(df_energy['light'], ax=ax[0], kde=True)
ax[0].axvline(df_energy['light'].mean(), color='orange', linestyle='dashed', linewidth=2)
ax[0].axvline(df_energy['light'].median(), color='green', linestyle='dashed', linewidth=2)
ax[0].set_title('Distribution of Light')

sns.scatterplot(data=df_energy, x='light', y='Appliances', color='orange', ax=ax[1])
ax[1].set_title('Light vs Appliances')

plt.tight_layout()
plt.show()



# In[51]:


plt.figure(figsize=(20,15))
correlation = df_energy.corr()
sns.heatmap(abs(correlation) ,annot =True , cmap = 'coolwarm', linewidth = 1)
plt.show()


# In[ ]:


Corelation map [temperature columns]


# In[32]:


import matplotlib.pyplot as plt
import numpy as np


temp_cols = ['Appliances','lights','Tdewpoint']  
for col in temp_cols:
    fig = plt.figure(figsize=(9, 6))
    ax = fig.gca()
    feature = df_energy[col]
    label = df_energy['Appliances']
    
    
    correlation = feature.corr(label)
    
   
    plt.scatter(x=feature, y=label)
    plt.xlabel(col)
    plt.ylabel('Appliances')
    
    
    ax.set_title(f'Appliances vs {col} - Correlation: {correlation:.2f}')
    
    
    z = np.polyfit(df_energy[col], df_energy['Appliances'], 1)
    y_hat = np.poly1d(z)(df_energy[col])
    plt.plot(df_energy[col], y_hat, "r--", lw=1)
    
    
    plt.show()


# In[33]:


for col in temp_cols[1:-1]:
    fig = plt.figure(figsize=(9, 6))
    ax = fig.gca()
    feature = df_energy[col]
    label = df_energy['Appliances']
    correlation = feature.corr(label)
    plt.scatter(x=feature, y=label)
    plt.xlabel(col)
    plt.ylabel('Appliances')
    ax.set_title('Appliances vs ' + col + '- correlation: ' + str(correlation))
    z = np.polyfit(df_energy[col], df_energy['Appliances'], 1)
    y_hat = np.poly1d(z)(df_energy[col])

    plt.plot(df_energy[col], y_hat, "r--", lw=1)

plt.show()


# In[15]:


for col in temp_cols[:]:
  feature = df_energy[col]
  label = df_energy['Appliances']
  correaltion = feature.corr(label)
  print('the colreation of',col ,'with Appliances is',correaltion)


# In[16]:


Corelation maps with humdity columns


# In[35]:


import matplotlib.pyplot as plt
import numpy as np


hu_cols = ['lights','Visibility']  


for col in hu_cols:
    fig = plt.figure(figsize=(9, 6))
    ax = fig.gca()
    feature = df_energy[col]
    label = df_energy['Appliances']
    
    
    correlation = feature.corr(label)
    
   
    plt.scatter(x=feature, y=label, label='Data points')
    plt.xlabel(col)
    plt.ylabel('Appliances')
    
    
    ax.set_title(f'Appliances vs {col} - Correlation: {correlation:.2f}')
    
    
    z = np.polyfit(df_energy[col], df_energy['Appliances'], 1)
    y_hat = np.poly1d(z)(df_energy[col])
    plt.plot(df_energy[col], y_hat, "r--", lw=1, label='Fit line')
    
    
    plt.legend()
    plt.tight_layout()  
    plt.show()


# In[36]:


for col in hu_cols[:]:
  feature = df_energy[col]
  label = df_energy['Appliances']
  correaltion = feature.corr(label)
  print('the colreation of',col ,'with Appliances is',correaltion)


# In[ ]:


Corealtion maps of weather columns


# In[37]:


import matplotlib.pyplot as plt
import numpy as np
weather_cols = ['rv1','rv2']  

for col in weather_cols:
    fig = plt.figure(figsize=(9, 6))
    ax = fig.gca()
    feature = df_energy[col]
    label = df_energy['Appliances']
    
    correlation = feature.corr(label)
    
    plt.scatter(x=feature, y=label, label='Data points')
    plt.xlabel(col)
    plt.ylabel('Appliances')
    
    ax.set_title(f'Appliances vs {col} - Correlation: {correlation:.2f}')
    
    z = np.polyfit(feature, label, 1)
    y_hat = np.poly1d(z)(feature)
    plt.plot(feature, y_hat, "r--", lw=1, label='Fit line')
    
    
    plt.legend()
    plt.tight_layout()  
    plt.show()


# In[38]:


for col in weather_cols[:]:
  feature = df_energy[col]
  label = df_energy['Appliances']
  correaltion = feature.corr(label)
  print('The corealtion of',col,'with the Appliances is ', correaltion)


# In[ ]:


APPLICATION ENERGY COLUMN


# In[22]:


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


np.random.seed(0)
df_energy = pd.DataFrame({
    'Appliances': np.random.normal(loc=20, scale=10, size=1000),
    'month': np.random.choice(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], size=1000),
    'weekday': np.random.choice(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], size=1000),
    'hour': np.random.randint(0, 24, size=1000)
})

fig, ax = plt.subplots(2, 2, figsize=(15, 10))

sns.histplot(df_energy['Appliances'], ax=ax[0, 0], bins=30, kde=True)
ax[0, 0].set_title('Distribution of Appliances Energy')

month_eng = df_energy.groupby('month')['Appliances'].mean().reset_index()
sns.violinplot(x='month', y='Appliances', data=df_energy, ax=ax[0, 1])
ax[0, 1].set_title('Appliances Energy by Month')

weekday_eng = df_energy.groupby('weekday')['Appliances'].mean().reset_index()
sns.boxplot(x='weekday', y='Appliances', data=df_energy, ax=ax[1, 0])
ax[1, 0].set_title('Appliances Energy by Weekday')

hour_eng = df_energy.groupby('hour')['Appliances'].mean().reset_index()
sns.barplot(x='hour', y='Appliances', data=hour_eng, ax=ax[1, 1])
ax[1, 1].set_title('Appliances Energy by Hour')

plt.tight_layout()
plt.show()


# In[ ]:


Chart - 15 - Pair Plot


# In[39]:


plt.figure(figsize=(25,25))
pair=sns.pairplot(df_energy[temp_cols], diag_kind='kde')
plt.show()


# In[40]:


plt.figure(figsize=(25,25))
pair=sns.pairplot(df_energy[hu_cols], diag_kind='hist')
plt.show()


# In[41]:


plt.figure(figsize=(25,25))
pair=sns.pairplot(df_energy[weather_cols], diag_kind='hist')
plt.show()


# In[25]:


fig,ax=plt.subplots(2,2,figsize=(15,10))


dist=sns.distplot(df_energy['Appliances'],ax=ax[0,0])
dist.set_title('Distribution of Appliances Energy')


month_eng=pd.DataFrame(df_energy.groupby('month')['Appliances'].mean()).reset_index()
sns.violinplot(x=df_energy['month'],y=df_energy['Appliances'], ax=ax[0,1])


weekday_eng=pd.DataFrame(df_energy.groupby('weekday')['Appliances'].mean()).reset_index()

sns.boxplot(x=df_energy['weekday'],y=df_energy['Appliances'],ax=ax[1,0])

hour_eng=pd.DataFrame(df_energy.groupby('hour')['Appliances'].mean()).reset_index()
sns.barplot(x=hour_eng['hour'],y=hour_eng['Appliances'],ax=ax[1,1])


# In[ ]:


HYPOTHESIS STATEMENT 1


# In[43]:


data_weekday = df_energy[df_energy['weekday'] <= 5][['Appliances']]
data_weekend = df_energy[df_energy['weekday'] > 5][['Appliances']]

t_stat, p_val = stats.ttest_ind(data_weekday, data_weekend, equal_var=True)

print('T-Statistics value', t_stat)
print("P-Value", p_val)


# In[ ]:


HYPOTHESIS STATEMENT 2


# In[44]:


kitchen_rand= df_energy['temp_kitchen'].sample(1000)
N=len(kitchen_rand)

kitchen_rand_mean= kitchen_rand.mean()

nrt = 20

std_pop = df_energy['temp_kitchen'].std()


Z_stat = ((kitchen_rand_mean - nrt)/(std_pop/np.sqrt(N)))
print(f'Z_score is {Z_stat} ')

P_value=norm.cdf(Z_stat,0,1)
print(f'P_value is {P_value} ')


# In[ ]:


HYPOTHESIS STATEMENT 3


# In[45]:


data_month_1 = df_energy[df_energy['month'] == 1][['Appliances']]
data_month_2 = df_energy[df_energy['month'] == 2][['Appliances']]
data_month_3 = df_energy[df_energy['month'] == 3][['Appliances']]
data_month_4 = df_energy[df_energy['month'] == 4][['Appliances']]
data_month_5 = df_energy[df_energy['month'] == 5][['Appliances']]

t_stat, p_val = stats.ttest_ind(data_month_1, data_month_4,equal_var=True)

print('T-Statistics value', t_stat)
print("P-Value", p_val)


# In[ ]:


MISSING VALUES


# In[46]:


Missing_Values = df_energy.isnull().sum()
Missing_Values


# In[47]:


df= df_energy.copy()
col_list = list(df.describe().columns)


plt.figure(figsize=(25, 20))
plt.suptitle("Box Plot", fontsize=18, y=0.95)

for n, ticker in enumerate(col_list):

    ax = plt.subplot(8, 4, n + 1)

    plt.subplots_adjust(hspace=0.5, wspace=0.2)

    sns.boxplot(x=df[ticker],color='pink', ax = ax)

    ax.set_title(ticker.upper())


# In[48]:


import pandas as pd
import numpy as np

def find_outliers_iqr(data):
    # Calculate the first quartile (Q1) and third quartile (Q3) for each column
    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers_count = (data < lower_bound) | (data > upper_bound)
    num_outliers = outliers_count.sum()

    return num_outliers


outliers_per_column = find_outliers_iqr(df_energy)
print("Number of outliers per column:")
print(outliers_per_column.sort_values(ascending = False))


# In[49]:


for ftr in col_list:
  print(ftr,'\n')
  q_25= np.percentile(df[ftr], 25)
  q_75 = np.percentile(df[ftr], 75)
  iqr = q_75 - q_25
  print('Percentiles: 25th=%.3f, 75th=%.3f, IQR=%.3f' % (q_25, q_75, iqr))
  
  cut_off = iqr * 1.5
  lower = q_25 - cut_off
  upper = q_75 + cut_off
  print(f"\nlower = {lower} and upper = {upper} \n ")
  
  outliers = [x for x in df[ftr] if x < lower or x > upper]
  print('Identified outliers: %d' % len(outliers))
  
  if len(outliers)!=0:

    def bin(row):
      if row[ftr]> upper:
        return upper
      if row[ftr] < lower:
        return lower
      else:
        return row[ftr]



    df[ftr] =  df.apply (lambda row: bin(row), axis=1)
    print(f"{ftr} Outliers Removed")
  print("\n-------\n")


# In[50]:


plt.figure(figsize=(25, 20))
plt.suptitle("Box Plot without Outliers", fontsize=18, y=0.95)
for n, ticker in enumerate(col_list):

    ax = plt.subplot(8, 4, n + 1)

    plt.subplots_adjust(hspace=0.5, wspace=0.2)

    sns.boxplot(x=df[ticker],color='g' ,ax = ax)

    ax.set_title(ticker.upper())


# In[ ]:


FEATURE MANIPULATION AND SELECTION


# In[51]:


df = pd.read_csv(r"C:\Users\Shreya\Downloads\archive (3).zip")
data = {
    'temp_kitchen': [20, 21, 22],
    'temp_living_room': [21, 22, 23],
    'temp_office room':[22,23,24],
    'temp_bathroom':[23,24,25]
    
}
df = pd.DataFrame(data)
print(df.head())


# In[52]:


print(df.columns)


# In[53]:


print(df.columns)


df.drop('rv1', axis=1, inplace=True, errors='ignore')


df.drop('rv2', axis=1, inplace=True, errors='ignore')


print(df.head())


# In[54]:


from statsmodels.stats.outliers_influence import variance_inflation_factor
def calc_vif(X):
  vif = pd.DataFrame()
  vif['varabiles']= X.columns
  vif['VIF'] = [round(variance_inflation_factor(X.values,i),2) for i in range(X.shape[1])]
  return (vif)


# In[55]:


calc_vif(df[[i for i in df.describe().columns if i not in ['Appliances']]]).sort_values(by='VIF',ascending=False)
     


# In[ ]:


DATA SPLITTING


# In[19]:


import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv(r"C:\Users\Shreya\Downloads\archive (3).zip")  # Replace 'your_data.csv' with your actual data file

X = data.drop('rv1', axis=1) 
y = data['rv2']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

print(X_train.shape)
print(X_test.shape)


# In[21]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

data = pd.read_csv(r"C:\Users\Shreya\Downloads\archive (3).zip")  # Replace 'your_data.csv' with your actual data file
X = data.drop('rv1', axis=1) 
y = data['rv2']
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(X_train_scaled.shape)
print(X_test_scaled.shape)


# In[ ]:


ML MODEL IMPLEMENTATION


# In[22]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(0)
X = pd.DataFrame(np.random.rand(100, 5), columns=['A', 'B', 'C', 'D', 'E'])  # Features
y = pd.Series(np.random.rand(100))  # Target variable

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

linear_reg = LinearRegression().fit(X_train_scaled, y_train)

print("Training R^2 Score:", linear_reg.score(X_train_scaled, y_train))

y_pred = linear_reg.predict(X_test_scaled)

MSE = mean_squared_error(y_test, y_pred)
print("MSE:", MSE)

RMSE = np.sqrt(MSE)
print("RMSE:", RMSE)

r2 = r2_score(y_test, y_pred)
print("R2:", r2)

n = X_test.shape[0]
p = X_test.shape[1]
adjusted_r2 = 1 - (1 - r2) * ((n - 1) / (n - p - 1))
print("Adjusted R2:", adjusted_r2)


# In[25]:


from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

lr_train = lr.predict(X_train_scaled)

y_pred_lr = lr.predict(X_test_scaled)

mse_lr_train = mean_squared_error(y_train, lr_train)
mse_lr_test = mean_squared_error(y_test, y_pred_lr)
r2_lr_train = r2_score(y_train, lr_train)
r2_lr_test = r2_score(y_test, y_pred_lr)

print("LinearRegression Mean Squared Error:", mse_lr_test)
print("LinearRegression R^2 Score:", r2_lr_test)


ridge = Ridge()

ridge.fit(X_train_scaled, y_train)

r_train = ridge.predict(X_train_scaled)

y_pred_r = ridge.predict(X_test_scaled)

mse_r_train = mean_squared_error(y_train, r_train)
mse_r_test = mean_squared_error(y_test, y_pred_r)
r2_r_train = r2_score(y_train, r_train)
r2_r_test = r2_score(y_test, y_pred_r)

print("Ridge Mean Squared Error:", mse_r_test)
print("Ridge R^2 Score:", r2_r_test)


lasso = Lasso()

lasso.fit(X_train_scaled, y_train)

l_train = lasso.predict(X_train_scaled)

y_pred_l = lasso.predict(X_test_scaled)

mse_l_train = mean_squared_error(y_train, l_train)
mse_l_test = mean_squared_error(y_test, y_pred_l)
r2_l_train = r2_score(y_train, l_train)
r2_l_test = r2_score(y_test, y_pred_l)

print("Lasso Mean Squared Error:", mse_l_test)
print("Lasso R^2 Score:", r2_l_test)


# In[26]:


import matplotlib.pyplot as plt
import numpy as np  


plt.figure(figsize=(8, 5))
plt.plot(10**(y_pred_lr))
plt.plot(10**(np.array(y_test)))
plt.legend(["Predicted", "Actual"])
plt.show()


# In[18]:


import matplotlib.pyplot as plt
import numpy as np


print(f"Length of y_pred_lr: {len(y_pred_lr)}")
print(f"Length of y_pred_r: {len(y_pred_r)}")
print(f"Length of y_pred_l: {len(y_pred_l)}")
print(f"Length of y_test: {len(y_test)}")


start_index = 0  
end_index = 50   

if end_index > len(y_test):
    end_index = len(y_test)


plt.figure(figsize=(20, 7))
plt.plot(range(start_index, end_index), y_pred_lr[start_index:end_index], marker='o', linestyle='-', color='indigo', label='LinearRegression')
plt.plot(range(start_index, end_index), y_pred_r[start_index:end_index], marker='x', linestyle='-', color='green', label='Ridge')
plt.plot(range(start_index, end_index), y_pred_l[start_index:end_index], marker='s', linestyle='-', color='blue', label='Lasso')
plt.plot(range(start_index, end_index), np.array(y_test[start_index:end_index]), marker='d', linestyle='-', color='red', label='Actual')


plt.legend()
plt.title("Sample of Actual vs Predicted Values of Linear Regression, Ridge, and Lasso Models")
plt.show()


# In[9]:


import matplotlib.pyplot as plt
import numpy as np


y_pred_lr = np.random.rand(1000) 
y_pred_r = np.random.rand(1000)   
y_pred_l = np.random.rand(1000)   
y_test = np.random.rand(1000)      


plt.figure(figsize=(15, 7))


plt.plot(y_pred_lr[500:550], color='indigo', marker='o', linestyle='-', label='Linear Regression')
plt.plot(y_pred_r[500:550], color='green', marker='o', linestyle='-', label='Ridge')
plt.plot(y_pred_l[500:550], color='blue', marker='o', linestyle='-', label='Lasso')
plt.plot(y_test[500:550], color='red', marker='o', linestyle='-', label='Actual')


plt.legend()
plt.title("Sample of Actual vs Predicted Values from Different Models", fontsize=14)
plt.xlabel("Sample Index", fontsize=12)
plt.ylabel("Values", fontsize=12)


plt.show()



# In[33]:


import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

 
ridge_params = {'alpha': [0.001, 0.01, 0.1, 0.5, 1, 2, 5]}
lasso_params = {'alpha': [0.0001, 0.001, 0.01, 0.1, 0.2, 0.5, 1]}


ridge = Ridge()
lasso = Lasso()


ridge_cv = GridSearchCV(ridge, param_grid=ridge_params, scoring='neg_mean_squared_error', cv=5)
lasso_cv = GridSearchCV(lasso, param_grid=lasso_params, scoring='neg_mean_squared_error', cv=5)


ridge_cv.fit(X_train_scaled, y_train)
lasso_cv.fit(X_train_scaled, y_train)


ridge_best = Ridge(alpha=ridge_cv.best_params_['alpha']).fit(X_train_scaled, y_train)
lasso_best = Lasso(alpha=lasso_cv.best_params_['alpha']).fit(X_train_scaled, y_train)


y_train_ridge = ridge_best.predict(X_train_scaled)
y_train_lasso = lasso_best.predict(X_train_scaled)


y_pred_ridge = ridge_best.predict(X_test_scaled)
y_pred_lasso = lasso_best.predict(X_test_scaled)


mse_ridge_train = mean_squared_error(y_train, y_train_ridge)
mse_ridge_test = mean_squared_error(y_test, y_pred_ridge)
r2_ridge_train = r2_score(y_train, y_train_ridge)
r2_ridge_test = r2_score(y_test, y_pred_ridge)


mse_lasso_train = mean_squared_error(y_train, y_train_lasso)
mse_lasso_test = mean_squared_error(y_test, y_pred_lasso)
r2_lasso_train = r2_score(y_train, y_train_lasso)
r2_lasso_test = r2_score(y_test, y_pred_lasso)


print("Ridge Regression - Best Alpha:", ridge_cv.best_params_['alpha'])
print("Ridge Mean Squared Error (Test):", mse_ridge_test)
print("Ridge R^2 Score (Test):", r2_ridge_test)
mse_percent_ridge = mse_ridge_test * 100
r2_percent_ridge = r2_ridge_test * 100
print("Ridge - Mean Squared Error: {:.2f}%".format(mse_percent_ridge))
print("Ridge - R-squared: {:.2f}%".format(r2_percent_ridge))

print("\nLasso Regression - Best Alpha:", lasso_cv.best_params_['alpha'])
print("Lasso Mean Squared Error (Test):", mse_lasso_test)
print("Lasso R^2 Score (Test):", r2_lasso_test)
mse_percent_lasso = mse_lasso_test * 100
r2_percent_lasso = r2_lasso_test * 100
print("Lasso - Mean Squared Error: {:.2f}%".format(mse_percent_lasso))
print("Lasso - R-squared: {:.2f}%".format(r2_percent_lasso))


# In[34]:


list_lr=['LinearRegression',mse_l_train,mse_l_test,r2_l_train,r2_l_test]

score = pd.DataFrame(columns = ['Model' , 'Train MSE', 'Test MSE' , 'Train R2_Score', 'Test R2_Score'])

score.loc[len(score)]=list_lr

list_ridge=['Ridge',mse_ridge_train,mse_ridge_test,r2_ridge_train,r2_ridge_test]

score.loc[len(score)]=list_ridge

list_lasso=['Lasso',mse_lasso_train,mse_lasso_test,r2_lasso_train,r2_lasso_test]

score.loc[len(score)]=list_lasso
print(score)


# In[ ]:


ML MODEL 2


# In[35]:


from sklearn.linear_model import ElasticNet

elasticnet = ElasticNet(alpha=0.1, l1_ratio=0.5)

elasticnet.fit(X_train_scaled,y_train)

y_pred_en = elasticnet.predict(X_test)

MSE  = mean_squared_error(10**(y_test), 10**(y_pred_en))
print("MSE :" , MSE)

RMSE = np.sqrt(MSE)
print("RMSE :" ,RMSE)

r2 = r2_score(10**(y_test), 10**(y_pred_en))
print("R2 :" ,r2)
print("Adjusted R2 : ",1-(1-r2_score(10**(y_test), 10**(y_pred_en)))*((X_test.shape[0]-1)/(X_test.shape[0]-X_test.shape[1]-1)))
     


# In[36]:


plt.figure(figsize=(8,5))
plt.plot(10**(y_pred_en))
plt.plot((np.array(10**(y_test))))
plt.legend(["Predicted","Actual"])
plt.show()


# In[37]:


elastic = ElasticNet()
parameters = {'alpha': [1e-15,1e-13,1e-10,1e-8,1e-5,1e-4,1e-3,1e-2,1e-1,1,5,10,20,30,40,45,50,55,60,100],'l1_ratio':[0.3,0.4,0.5,0.6,0.7,0.8]}
elastic_regressor = GridSearchCV(elastic, parameters, scoring='neg_mean_squared_error',cv=5)
elastic_regressor.fit(X_train_scaled, y_train)

print("The best fit alpha value is found out to be :" ,elastic_regressor.best_params_)
print("\nUsing ",elastic_regressor.best_params_, " the negative mean squared error is: ", elastic_regressor.best_score_)

y_pred_elastic = elastic_regressor.predict(X_test_scaled)

MSE  = mean_squared_error(10**(y_test), 10**(y_pred_elastic))
print("MSE :" , MSE)

RMSE = np.sqrt(MSE)
print("RMSE :" ,RMSE)

r2 = r2_score(10**(y_test), 10**(y_pred_elastic))
print("R2 :" ,r2)
print("Adjusted R2 : ",1-(1-r2_score(10**(y_test), 10**(y_pred_elastic)))*((X_test_scaled.shape[0]-1)/(X_test_scaled.shape[0]-X_test_scaled.shape[1]-1)))

y_train_elastic=elastic_regressor.predict(X_train_scaled)

mse_en_train = mean_squared_error(y_train, y_train_elastic)
mse_en_test = mean_squared_error(y_test, y_pred_elastic)
r2_en_train = r2_score(y_train, y_train_elastic)
r2_en_test = r2_score(y_test, y_pred_elastic)
     


# In[38]:


dtr_list=['Elasticnet',mse_en_train,mse_en_test,r2_en_train,r2_en_test]
score.loc[len(score)]=dtr_list
score


# In[ ]:


ML MODEL 3


# In[40]:


import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = DecisionTreeRegressor(random_state=42)


model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

mse_DT = mean_squared_error(y_test, y_pred)
r2_DT = r2_score(y_test, y_pred)

print("Decision Tree Regressor - Mean Squared Error:", mse_DT)
print("Decision Tree Regressor - R-squared:", r2_DT)


metrics = ['Mean Squared Error', 'R-squared']
scores = [mse_DT, r2_DT]

plt.figure(figsize=(8, 5))
plt.bar(metrics, scores, color=['blue', 'green'])
plt.title('Decision Tree Regressor Evaluation Metrics')
plt.ylabel('Score')
plt.show()


# In[42]:


import matplotlib.pyplot as plt
import seaborn as sns  
import numpy as np

sns.regplot(x=y_test, y=y_pred, color='green')


plt.xlabel('True Values')
plt.ylabel('Predictions')


plt.show()


# In[43]:


plt.figure(figsize=(8,5))
plt.plot(10**(y_pred))
plt.plot((np.array(10**(y_test))))
plt.legend(["Predicted","Actual"])
plt.show()


# In[44]:


h_param= {'max_depth': [None, 15, 20, 25],
              'min_samples_split': [20, 25, 30],
              'min_samples_leaf': [4, 8, 12]}


grid_search = GridSearchCV(model, h_param, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(X_train_scaled, y_train)
print('Best parameters:', grid_search.best_params_)

dt_best = DecisionTreeRegressor(max_depth=grid_search.best_params_['max_depth'],
                                    min_samples_split=grid_search.best_params_['min_samples_split'],
                                    min_samples_leaf=grid_search.best_params_['min_samples_leaf'],
                                    random_state=0)


dt_best.fit(X_train_scaled, y_train)

dtr_train=dt_best.predict(X_train_scaled)


y_pred = dt_best.predict(X_test_scaled)

mse_dsT_train=mean_squared_error(y_train,dtr_train)
mse_dsT_test = mean_squared_error(y_test, y_pred)
r2_dsT_train = r2_score(y_train, dtr_train)
r2_dsT_test = r2_score(y_test, y_pred)

print("Mean squared error: ", mse_dsT_test)
print("R-squared: ", r2_dsT_test)


# In[45]:


dtr_list=['DecisionTree',mse_dsT_train,mse_dsT_test,r2_dsT_train,r2_dsT_test]
score.loc[len(score)]=dtr_list
score


# In[47]:


import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


model = ExtraTreesRegressor(random_state=42)


model.fit(X_train_scaled, y_train)


y_pred = model.predict(X_test_scaled)


mse_br = mean_squared_error(y_test, y_pred)
r2_br = r2_score(y_test, y_pred)

print("Extra Trees Regressor - Mean Squared Error:", mse_br)
print("Extra Trees Regressor - R-squared:", r2_br)


metrics = ['Mean Squared Error', 'R-squared']
scores = [mse_br, r2_br]

plt.figure(figsize=(8, 5))
plt.bar(metrics, scores, color=['purple', 'orange'])
plt.title('Extra Trees Regressor Evaluation Metrics')
plt.ylabel('Score')
plt.show()


# In[48]:


plt.scatter(y_test, y_pred)
plt.xlabel('Actual Target')
plt.ylabel('Predicted Target')
plt.title('Extra Tree Regressor - Actual vs Predicted')
sns.regplot(x=y_test, y=y_pred, scatter=False, color='red')
plt.show()


# In[9]:


import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


from sklearn.datasets import load_diabetes

data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)  
y = pd.Series(data.target)  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


etr = ExtraTreesRegressor(random_state=42)


etr.fit(X_train_scaled, y_train)


y_pred_train = etr.predict(X_train_scaled)
y_pred_test = etr.predict(X_test_scaled)


mse_br_train = mean_squared_error(y_train, y_pred_train)
mse_br_test = mean_squared_error(y_test, y_pred_test)
r2_br_train = r2_score(y_train, y_pred_train)
r2_br_test = r2_score(y_test, y_pred_test)


columns = ['Model', 'MSE Train', 'MSE Test', 'R2 Train', 'R2 Test']
score = pd.DataFrame(columns=columns)


br_list = ['ExtraTreeRegressor', mse_br_train, mse_br_test, r2_br_train, r2_br_test]


score.loc[len(score)] = br_list


print(score)


# In[10]:


br_list=['ExtraTreeRegressor',mse_br_train,mse_br_test,r2_br_train,r2_br_test]

score.loc[len(score)]=br_list
score
     


# In[13]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt  # Importing matplotlib.pyplot for plotting
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_diabetes  


data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)  
y = pd.Series(data.target)  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


etr = ExtraTreesRegressor(random_state=42)


etr.fit(X_train_scaled, y_train)


y_pred_train = etr.predict(X_train_scaled)
y_pred_test = etr.predict(X_test_scaled)


mse_br_train = mean_squared_error(y_train, y_pred_train)
mse_br_test = mean_squared_error(y_test, y_pred_test)
r2_br_train = r2_score(y_train, y_pred_train)
r2_br_test = r2_score(y_test, y_pred_test)


columns = ['Model', 'Train MSE', 'Test MSE', 'Train R2_Score', 'Test R2_Score']
score = pd.DataFrame(columns=columns)


br_list = ['ExtraTreeRegressor', mse_br_train, mse_br_test, r2_br_train, r2_br_test]


score.loc[len(score)] = br_list


print(score)


fig, ax = plt.subplots(1, 2, figsize=(15, 10))


score.plot(x="Model", y=['Train MSE', 'Test MSE'], kind="bar", title='MSE Score Results', ax=ax[0])


score.plot(x="Model", y=['Train R2_Score', 'Test R2_Score'], kind="bar", title='R2 Score Results', ax=ax[1])


plt.show()


# In[1]:


get_ipython().system(' pip install eli5')


# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_diabetes  
import eli5  
data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)  
y = pd.Series(data.target)  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


etr = ExtraTreesRegressor(random_state=42)


etr.fit(X_train_scaled, y_train)


y_pred_train = etr.predict(X_train_scaled)
y_pred_test = etr.predict(X_test_scaled)


mse_br_train = mean_squared_error(y_train, y_pred_train)
mse_br_test = mean_squared_error(y_test, y_pred_test)
r2_br_train = r2_score(y_train, y_pred_train)
r2_br_test = r2_score(y_test, y_pred_test)


columns = ['Model', 'Train MSE', 'Test MSE', 'Train R2_Score', 'Test R2_Score']
score = pd.DataFrame(columns=columns)


br_list = ['ExtraTreeRegressor', mse_br_train, mse_br_test, r2_br_train, r2_br_test]


score.loc[len(score)] = br_list


print(score)


eli5.explain_weights(etr, feature_names=list(X.columns))


# In[5]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_diabetes  
import eli5  
import pickle  
data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)  
y = pd.Series(data.target) 


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


etr = ExtraTreesRegressor(random_state=42)


etr.fit(X_train_scaled, y_train)


y_pred_train = etr.predict(X_train_scaled)
y_pred_test = etr.predict(X_test_scaled)


mse_br_train = mean_squared_error(y_train, y_pred_train)
mse_br_test = mean_squared_error(y_test, y_pred_test)
r2_br_train = r2_score(y_train, y_pred_train)
r2_br_test = r2_score(y_test, y_pred_test)


columns = ['Model', 'Train MSE', 'Test MSE', 'Train R2_Score', 'Test R2_Score']
score = pd.DataFrame(columns=columns)


br_list = ['ExtraTreeRegressor', mse_br_train, mse_br_test, r2_br_train, r2_br_test]


score.loc[len(score)] = br_list


print(score)


filename = 'finalized_model.sav'
pickle.dump(etr, open(filename, 'wb'))  
print(f"Model saved to {filename}")


# In[7]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_diabetes  
import eli5  
import pickle  
data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)  
y = pd.Series(data.target)  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


etr = ExtraTreesRegressor(random_state=42)


etr.fit(X_train_scaled, y_train)


filename = 'finalized_model.sav'
pickle.dump(etr, open(filename, 'wb'))


loaded_model = pickle.load(open(filename, 'rb'))


y_pred_best = loaded_model.predict(X_test_scaled)



print("Predictions:", y_pred_best)
print("True values:", y_test.values)



# In[ ]:




