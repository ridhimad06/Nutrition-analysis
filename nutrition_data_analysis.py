import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import string
from collections import Counter

# dataset
df = pd.read_csv('menu.csv')
print("No of rows and columns:",df.shape)
df.describe()
#  Preview dataset
print("Dataset Preview:")
print(df.head())


#  Clean Item Names

# Convert to lowercase
df['clean_item'] = df['Item'].str.lower()

# remove punctuation
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

# Apply function
df['clean_item'] = df['clean_item'].apply(remove_punctuation)

print("\nCleaned Item Names:")
print(df[['Item', 'clean_item']].head())


#  Remove Stopwords

stopwords = {'and', 'with', 'the', 'a', 'of', 'in'}

def remove_stopwords(text):
    words = text.split()
    filtered_words = []
    
    for word in words:
        if word not in stopwords:
            filtered_words.append(word)
    
    return ' '.join(filtered_words)

df['no_stopwords'] = df['clean_item'].apply(remove_stopwords)

print("\nAfter Removing Stopwords:")
print(df[['clean_item', 'no_stopwords']].head())


# Word Frequency Analysis

all_words = ' '.join(df['no_stopwords']).split()
word_freq = Counter(all_words)

print("\nTop 10 Most Common Words:")
print(word_freq.most_common(10))


# Word Length Distribution

word_lengths = []

for word in all_words:
    word_lengths.append(len(word))


plt.figure()
plt.hist(word_lengths)
plt.title("Word Length Distribution")
plt.xlabel("Word Length")
plt.ylabel("Frequency")
plt.show()


#Bar Chart

category_counts = df['Category'].value_counts()

plt.figure()
plt.bar(category_counts.index, category_counts.values)
plt.title("Menu Category Distribution")
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()

# Cross Tabulation

df['Calorie_Level'] = pd.cut(df['Calories'],
                            bins=[0, 200, 400, 600, 1000],
                            labels=['Low', 'Medium', 'High', 'Very High'])

tab1 = pd.crosstab(df['Category'], df['Calorie_Level'])

print("\nCategory vs Calorie Level:")
print(tab1)

# Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(tab1, annot=True, cmap='YlGnBu')
plt.title("Heatmap: Category vs Calorie Level")
plt.xlabel("Calorie Level")
plt.ylabel("Category")
plt.show()


# Sorting Items by Calories

tab2 = df[['Item', 'Calories']].sort_values('Calories', ascending=False)

print("\nTop 10 High-Calorie Items:")
print(tab2.head(10))


# Groupby Analysis

tab3 = df.groupby('Category')['Calories'].mean()

print("\nAverage Calories by Category:")
print(tab3)

#  Histogram + Boxplot

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Histogram
sns.histplot(df['Calories'], ax=axes[0])
axes[0].set_title('Calories Distribution')
axes[0].set_xlabel('Calories')
axes[0].set_ylabel('Count')

# Boxplot
sns.boxplot(x='Category', y='Calories', data=df, ax=axes[1])
axes[1].set_title('Calories by Category')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()


#  Pairplot

sns.pairplot(df[['Calories', 'Total Fat', 'Carbohydrates', 'Protein']])
plt.show()


# Regression Plot

plt.figure()
sns.regplot(x='Total Fat', y='Calories', data=df)
plt.title("Calories vs Total Fat")
plt.show()

# Keywords in High-Calorie Items

high_cal_df = df[df['Calories'] > 500]

high_text = ' '.join(high_cal_df['no_stopwords'])
high_words = high_text.split()

high_freq = Counter(high_words)

print("\nTop Words in High-Calorie Items:")
print(high_freq.most_common(10))


#Summary

summary = """
This project analyzes the McDonald's menu dataset using both data analysis 
and text processing techniques.

Text processing techniques such as lowercasing, punctuation removal, and 
stopword removal help in identifying important keywords from item names.

Data analysis shows:
1. Some categories contain more high-calorie items.
2. Items with higher fat tend to have higher calories.
3. Certain food types like burgers and chicken appear frequently.

Combining text analysis with visualization provides deeper insights into the dataset.
"""

print("\nSummary:")
print(summary)
