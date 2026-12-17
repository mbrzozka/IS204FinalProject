import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load dataset
df = pd.read_csv("OnlineNewsPopularity.csv")

# Remove leading/trailing spaces from column names
df.columns = df.columns.str.strip()

# ====================================================
# ====================================================
# Topic VS Engagement (Shares)
# ====================================================
# ====================================================

# Put content channel variables into a list for iteration
topics = [
    'data_channel_is_lifestyle',
    'data_channel_is_entertainment',
    'data_channel_is_bus',
    'data_channel_is_socmed',
    'data_channel_is_tech',
    'data_channel_is_world'

]

#Create empty list to hold results
results = []

# For each topic, calculate the average shares and append to results list
for topic in topics:
    avg = df[df[topic] == 1]['shares'].mean()
    results.append([topic, avg])

# Create a DataFrame from the results list with columns for topic and average shares
results_df = pd.DataFrame(
    results,
    columns=['Topic', 'Average Shares']
)

# Sort the DataFrame by average shares in descending order
results_df = results_df.sort_values(
    'Average Shares',
    ascending=False
)

# Print the results to the console
print("\nAverage Shares by Topic")
print(results_df)

# Convert variable names to easy-to-read labels
topic_labels = {
    'data_channel_is_lifestyle': 'Lifestyle',
    'data_channel_is_socmed': 'Social Media',
    'data_channel_is_tech': 'Technology',
    'data_channel_is_bus': 'Business',
    'data_channel_is_entertainment': 'Entertainment',
    'data_channel_is_world': 'World'
}

# Add a new column to the results DataFrame with the display labels for each topic
results_df['Display Topic'] = results_df['Topic'].replace(topic_labels)

# Create a horizontal bar chart to visualize average shares by article topic
plt.figure(figsize=(10, 6))

# Plot the horizontal bar chart
plt.barh(
    results_df['Display Topic'],
    results_df['Average Shares']
)

# Display the highest average at the top
plt.gca().invert_yaxis()

# Set the title and axis labels for the chart
plt.title('Average Shares by Article Topic', fontsize=18)
plt.xlabel('Average Shares', fontsize=16)
plt.ylabel('Article Topic', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

# Adjust the layout of the plot to prevent overlapping elements
plt.tight_layout()

# Display the plot
plt.show()

# =====================================================
# =====================================================
# Sentiment VS Shares
# =====================================================
# =====================================================

# Create a list of sentiment related variables
sentiment_vars = [
    'global_sentiment_polarity',
    'title_sentiment_polarity',
    'global_rate_positive_words',
    'global_rate_negative_words'
]

# Print the title for the sentiment correlations section
print("\nSentiment Correlations")

# For each sentiment variable, calculate the correlation with shares and print the result
for var in sentiment_vars:
    corr = df[var].corr(df['shares'])
    print(f"{var}: {corr}")

# Create a scatter plot to visualize the relationship between global sentiment polarity and shares
plt.figure(figsize=(10, 6))

# Plot the scatter plot with global sentiment polarity on the x-axis and shares on the y-axis, using 
# a low alpha value for better visibility of overlapping points
plt.scatter(
    df['global_sentiment_polarity'],
    df['shares'],
    alpha=0.2
)

# Set the y-axis to a logarithmic scale to better visualize the distribution of shares
plt.yscale('log')

# Set the title and axis labels for the scatter plot
plt.title('Global Sentiment Polarity vs Shares (Log Scale)', fontsize=18)
plt.xlabel('Global Sentiment Polarity', fontsize=16)
plt.ylabel('Shares (Log Scale)', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

# Adjust the layout of the plot to prevent overlapping elements
plt.tight_layout()

# Display the scatter plot
plt.show()

# =====================================================
# Boxplot of Shares by Topic
# =====================================================

# Create an empty list to hold the topic data for the boxplot
topic_data = []

# Create a dictionary to map topic names to their corresponding column names in the dataset
topic_names = {
    'Lifestyle': 'data_channel_is_lifestyle',
    'Entertainment': 'data_channel_is_entertainment',
    'Business': 'data_channel_is_bus',
    'Social Media': 'data_channel_is_socmed',
    'Tech': 'data_channel_is_tech',
    'World': 'data_channel_is_world'
}

# For each topic, extract the shares for articles in that topic and append to the topic_data list
for topic_name, column in topic_names.items():
    shares = df[df[column] == 1]['shares']
    for share in shares:
        topic_data.append([topic_name, share])

# Create a DataFrame from the topic_data list with columns for topic and shares
box_df = pd.DataFrame(
    topic_data,
    columns=['Topic', 'Shares']
)

# Create a boxplot to visualize the distribution of shares by topic
plt.figure(figsize=(12, 6))

# Sort topics from highest to lowest average shares
topic_order = (
    box_df.groupby('Topic')['Shares']
    .mean()
    .sort_values(ascending=False)
    .index
    .tolist()
)

# Plot the boxplot with topics ordered by descending average shares
sns.boxplot(
    data=box_df,
    x='Topic',
    y='Shares',
    order=topic_order
)

# Set the y-axis to a logarithmic scale
plt.yscale('log')

# Set the title and axis labels for the boxplot
plt.title('Distribution of Shares by Topic', fontsize=18)
plt.xlabel('Topic', fontsize=18)
plt.ylabel('Shares (Log Scale)', fontsize=18)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)

# Adjust the layout of the plot
plt.tight_layout()

# Display the plot
plt.show()
