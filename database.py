import sqlite3
import pandas as pd
from datetime import datetime
import os

DB_PATH = "fake_news.db"

def init_db():
    """Initialize the SQLite database and create tables if they don't exist"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Create table with all required columns
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            Article TEXT NOT NULL,
            Classification TEXT NOT NULL,
            Date TEXT NOT NULL,
            LLM TEXT,
            Sentiment TEXT,
            Topic TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()

def check_article_exists(article_text):
    """Check if an article already exists in the database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Sanitize text for SQL
    sanitized_text = article_text.replace("'", "''")

    cursor.execute(
        "SELECT Article, Classification, LLM, Topic, Sentiment FROM articles WHERE Article = ?",
        (article_text,)
    )

    result = cursor.fetchone()
    conn.close()

    if result:
        return {
            'exists': True,
            'Article': result[0],
            'Classification': result[1],
            'LLM': result[2],
            'Topic': result[3],
            'Sentiment': result[4]
        }
    else:
        return {'exists': False}

def insert_article(article, classification, date, llm, sentiment, topic):
    """Insert a new article into the database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO articles (Article, Classification, Date, LLM, Sentiment, Topic)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (article, classification, str(date), llm, sentiment, topic))

    conn.commit()
    conn.close()

def get_all_articles():
    """Get all articles from the database as a DataFrame"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM articles", conn)
    conn.close()
    return df

def get_classification_count(classification_type):
    """Get count of articles by classification type"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT COUNT(*) FROM articles WHERE Classification = ?",
        (classification_type,)
    )

    count = cursor.fetchone()[0]
    conn.close()
    return count

def get_articles_by_date_range(days):
    """Get articles within a specific date range"""
    conn = sqlite3.connect(DB_PATH)

    # SQLite date query
    query = f"""
        SELECT * FROM articles
        WHERE DATE(Date) >= DATE('now', '-{days} days')
    """

    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def get_articles_by_classification(classification_type):
    """Get articles by classification type"""
    conn = sqlite3.connect(DB_PATH)

    query = """
        SELECT Article FROM articles
        WHERE Classification = ?
    """

    df = pd.read_sql_query(query, conn, params=(classification_type,))
    conn.close()
    return df

def get_sentiment_counts(classification_filter=None):
    """Get sentiment counts, optionally filtered by classification"""
    conn = sqlite3.connect(DB_PATH)

    if classification_filter:
        query = """
            SELECT Sentiment, COUNT(*) as count
            FROM articles
            WHERE Classification = ?
            GROUP BY Sentiment
        """
        df = pd.read_sql_query(query, conn, params=(classification_filter,))
    else:
        query = """
            SELECT Sentiment, COUNT(*) as count
            FROM articles
            GROUP BY Sentiment
        """
        df = pd.read_sql_query(query, conn)

    conn.close()
    return df

# Initialize database on import
init_db()
