# 📈 Analytics Dashboard Features

## Overview
The Analytics Dashboard provides comprehensive, interactive insights into fake news detection patterns, model performance, and article characteristics. Built with **Plotly** for modern, interactive visualizations and **SQLite** for efficient data storage.

---

## 🎯 Key Features

### 1. **Key Performance Metrics** (Section 1)
- **Total Articles Analyzed**: Shows the count of all analyzed articles
- **Fake News Detected**: Count and percentage of fake articles
- **Real News Verified**: Count and percentage of real articles
- **Detection Confidence**: Overall confidence score based on classification distribution
- All metrics are displayed in clean, easy-to-read metric cards

### 2. **Classification Distribution** (Section 2)
- **Interactive Donut Chart**: Hover to see exact counts and percentages
- **Real-time Statistics**: Breakdown of fake vs real classifications
- **Dynamic Insights**: Contextual insights based on the fake news percentage
- **Color-coded**: Red for fake, green for real news

### 3. **Detection Trends Over Time** (Section 3)
- **Timeline Visualization**: Daily trends of fake vs real news detection
- **Interactive Line Chart**: Hover over points for detailed information
- **Trend Analysis**: Automatic detection of increasing/decreasing patterns
- **Date-based Filtering**: View trends for specific time periods

### 4. **Text Length Analysis** (Section 4)
- **Word Count Distribution**: Box plots comparing word counts
- **Character Length Distribution**: Box plots comparing article lengths
- **Statistical Comparison**: Average word counts for fake vs real articles
- **Outlier Detection**: Identifies unusually long or short articles

### 5. **Sentiment Analysis** (Section 5)
- **Overall Sentiment Bar Chart**: Distribution of positive, neutral, and negative sentiments
- **Sentiment by Classification**: Grouped comparison of sentiment across fake/real news
- **Color-coded**: Green (positive), yellow (neutral), red (negative)
- **Insights**: Identifies the predominant sentiment in fake news articles

### 6. **Word Cloud Analysis** (Section 6)
- **Fake News Word Cloud**: Most frequent words in fake articles (red theme)
- **Real News Word Cloud**: Most frequent words in real articles (green theme)
- **Text Cleaning**: Automatic removal of URLs and special characters
- **Side-by-side Comparison**: Easy visual comparison of vocabulary

### 7. **Top Topics Detected** (Section 7)
- **Horizontal Bar Chart**: Top 15 most discussed topics
- **Interactive Colors**: Color gradient based on frequency
- **Topic Extraction**: Parsed from LDA topic modeling results
- **Usage Insights**: Shows trending subjects in news articles

### 8. **Model Performance Metrics** (Section 8)
- **Training Dataset Statistics**: Total samples, fake/real distribution
- **Model Metrics**: Accuracy (95%), Precision, Recall, F1 Score
- **Performance Indicators**: AUC-ROC score and training time
- **Training Distribution Chart**: Visual breakdown of training data
- **Based on Real Data**: Loads actual training dataset (~76,000 articles)

### 9. **Recent Classifications** (Section 9)
- **Interactive Table**: Last 10 classified articles
- **Key Information**: Date, classification, sentiment, topics, and article preview
- **Sortable & Searchable**: Easy navigation through recent results
- **Quick Reference**: Quick access to recently analyzed content

---

## 🔍 Advanced Filtering Options

### Date Range Filters
- **Predefined Periods**:
  - Last 7 Days
  - Last 30 Days
  - Last 90 Days
  - Last Year
  - All Time
- **Custom Range**: Select any custom date range

### Classification Filter
- Filter by Fake, Real, or both
- Multi-select capability

### Sentiment Filter
- Filter by Positive, Neutral, or Negative sentiment
- Multi-select capability
- Dynamic options based on available data

---

## 💡 Dynamic Insights

The dashboard automatically generates contextual insights including:

1. **Classification Insights**: Interprets the fake news percentage
2. **Trend Insights**: Identifies increasing or decreasing patterns
3. **Length Insights**: Compares text characteristics between fake and real news
4. **Sentiment Insights**: Highlights sentiment patterns in fake news
5. **Topic Insights**: Shows the most discussed topics
6. **Model Insights**: Explains model performance and reliability

---

## 🎨 Design Features

### Modern UI
- Clean, professional layout with wide page format
- Custom CSS styling for metric cards and insight boxes
- Consistent color scheme:
  - Red (#ff4c4c) for fake news
  - Green (#38d864) for real news
  - Purple gradient for accent elements

### Interactive Visualizations
- All charts built with Plotly for full interactivity
- Hover tooltips for detailed information
- Responsive design that works on all screen sizes
- Smooth animations and transitions

### User Experience
- Intuitive sidebar filters
- Clear section headers with emojis
- Helpful tooltips on metrics
- Loading indicators for long operations
- Cached data for faster performance

---

## 📊 Technical Implementation

### Data Sources
1. **SQLite Database** (`fake_news.db`):
   - Stores classified articles with metadata
   - Includes: Article text, Classification, Date, LLM analysis, Sentiment, Topics

2. **Training Dataset** (`dataset/Lemm_df_part_*.csv`):
   - 8 CSV files with preprocessed training data
   - ~76,000 articles total
   - Used for model performance metrics

### Caching Strategy
- **Data Cache**: 60-second TTL for recent articles
- **Training Data Cache**: 300-second TTL (less frequent updates)
- Improves performance by reducing database queries

### Libraries Used
- **Streamlit**: Web framework and UI components
- **Plotly**: Interactive visualizations (charts, graphs)
- **Pandas**: Data manipulation and analysis
- **Matplotlib**: Word cloud rendering
- **WordCloud**: Word cloud generation
- **SQLite3**: Database operations (via database.py)

---

## 🚀 Usage Instructions

### Installation
1. Ensure all dependencies are installed:
   ```bash
   pip install -r requirements.txt
   ```

2. Required packages added:
   - `plotly==5.18.0`

### Running the Dashboard
1. Start the Streamlit app:
   ```bash
   streamlit run Home.py
   ```

2. Navigate to the "Analytics" page from the sidebar

3. Use filters to customize your view

4. Hover over charts for detailed information

### Data Requirements
- The dashboard will show a warning if no data is available
- Start analyzing articles on the Home page to populate the database
- Analytics will update automatically as new articles are classified

---

## 🔧 Customization Options

### Adjusting Time Periods
Modify the date filters in the code:
```python
date_range = st.sidebar.selectbox(
    '📅 Time Period',
    ['All Time', 'Last 7 Days', 'Last 30 Days', 'Last 90 Days', 'Last Year', 'Custom Range']
)
```

### Changing Color Schemes
Update the color maps in visualizations:
```python
color_discrete_map={'Fake': '#ff4c4c', 'Real': '#38d864'}
```

### Modifying Cache TTL
Adjust cache durations based on your needs:
```python
@st.cache_data(ttl=60)  # Cache for 60 seconds
```

---

## 📈 Future Enhancement Ideas

1. **Export Functionality**: Download analytics as PDF/CSV
2. **Comparative Analysis**: Compare different time periods side-by-side
3. **Predictive Analytics**: Forecast fake news trends
4. **Real-time Alerts**: Notify when fake news spikes occur
5. **Source Tracking**: If source data is added to database
6. **Confidence Scores**: Display model confidence for each prediction
7. **Geographic Distribution**: If location data is available
8. **Share Functionality**: Share specific insights on social media

---

## 🐛 Troubleshooting

### Issue: No data displayed
- **Solution**: Analyze at least one article on the Home page first

### Issue: Charts not loading
- **Solution**: Ensure plotly is installed: `pip install plotly==5.18.0`

### Issue: Training data not loading
- **Solution**: Verify all 8 `Lemm_df_part_*.csv` files exist in the `dataset/` folder

### Issue: Date filters not working
- **Solution**: Ensure articles have valid dates in the database

---

## 📞 Support

For issues or feature requests related to the analytics dashboard:
- Check the main README.md for general app information
- Report bugs via GitHub issues
- Contact the development team

---

**Built with ❤️ using Streamlit, Plotly, and Python**
