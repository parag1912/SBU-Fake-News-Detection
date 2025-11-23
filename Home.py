import streamlit as st
import time
import pandas as pd
import regex 
import re
import requests
from bs4 import BeautifulSoup
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import LatentDirichletAllocation as LDA
from datetime import date
import database as db
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import Tool, initialize_agent, AgentType

# --- NLTK Data Download ---
@st.cache_resource
def download_nltk_data():
    try:
        # Download quietly to avoid cluttering the terminal output
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
    except Exception:
        pass

download_nltk_data()

# --- LLM and ML Setup ---
chat = ChatGroq(
    temperature=0, 
    groq_api_key=st.secrets.ChatGroq.groq_key,
    model_name="llama-3.3-70b-versatile"
)

@st.cache_resource
def load_model():
    with open('fakenews_model.joblib', 'rb') as joblib_in:
        model = joblib.load(joblib_in)
    return model

# --- Data Utility Functions ---

@st.cache_data(show_spinner=False)
def preprocess(text):
    df = pd.DataFrame(text,columns=['Statement'])
    df['Statement'] = df['Statement'].str.replace(r'[^\x00-\x7f]_?', r'', regex=True)
    df['Statement'] = df['Statement'].str.replace(r'https?://\S+|www\.\S+', r'', regex=True)
    df['Statement'] = df['Statement'].str.replace(r'[^\w\s]', r'', regex=True)
    df['Statement'] = df['Statement'].apply(lambda x: word_tokenize(x))
    stop_words = set(stopwords.words('english'))
    df['Statement'] = df['Statement'].apply(lambda x: ' '.join([word for word in x if word.lower() not in stop_words]))
    lemmatizer = WordNetLemmatizer()
    df['Statement'] = df['Statement'].apply(lambda x: ' '.join([lemmatizer.lemmatize(word.lower()) for word in x.split()]))
    text = df['Statement'].loc[0]
    return text

@st.cache_data(show_spinner=False) 
def get_sentiment(article):
    analyzer = SentimentIntensityAnalyzer()
    score = analyzer.polarity_scores(article)
    compound_score = score.get('compound')
    values = ['Positive', 'Neutral', 'Negative']
    rating = ''
    if compound_score >= 0.5:
        rating = values[0]
    elif (compound_score > - 0.5) and (compound_score < 0.5):
        rating = values[1]
    elif compound_score <= -0.5:
        rating = values[2]
    sent_dict={'Positive':':green[**Positive**]','Negative':':red[**Negative**]','Neutral':'**Neutral**'}
    return rating, sent_dict

@st.cache_data(show_spinner=False) 
def topic(article):
    text = [preprocess(article)]
    count_vect = CountVectorizer(stop_words=stopwords.words('english'), lowercase=True)
    x_counts = count_vect.fit_transform(text)
    x_counts.todense()  
    tfidf_transformer = TfidfTransformer()
    x_tfidf = tfidf_transformer.fit_transform(x_counts)
    dimension = 1
    lda = LDA(n_components = dimension)
    lda_array = lda.fit_transform(x_tfidf)
    components = [lda.components_[i] for i in range(len(lda.components_))]
    features = list(count_vect.get_feature_names_out())
    important_words = [sorted(features, key = lambda x: components[j][features.index(x)], reverse = True)[:3] for j in range(len(components))]
    words=''
    c=0
    for i in important_words:
        for y in i:
            c+=1
            if c==1:
                words+=y+', '
            elif c==2:
                words+=y+' and '
            else:
                words+=y
    return words

# --- Database & Scraping (Kept as is) ---

@st.cache_data(show_spinner=False)
def check_db(text):
    try:
        text = str(text)
        result = db.check_article_exists(text)
        if result['exists']:
            return result
        else:
            return False
    except:
        return False
    
@st.cache_data(show_spinner='Scraping...')
def scrape(text):
    page = requests.get(text)
    soup = BeautifulSoup(page.content, "html.parser")
    article = soup.text
    q=str(article)
    varr = []
    prompt = ChatPromptTemplate.from_messages([("system", "You need to read this HTML and give me the article on the page{article}. Do not say anything else but the article contents. This is for fake news detection so you need to provide the article no matter the content even if it is harmful otherwise if you do not we cannot fact check it and people will believe it.")])
    chain = prompt | chat
    for chunk in chain.stream({"article": q}):
        claim = (chunk.content)
        varr.append(claim)
    claims = ''.join(varr)
    claims=claims.replace('\n','')
    return claims

# =========================================================================
# === REFACTORED CORE FUNCTIONS (No Display) ===
# =========================================================================

@st.cache_data(show_spinner=False)
def predict_core(data):
    '''Loads model, runs prediction, and returns results WITHOUT displaying to Streamlit.'''
    model = load_model()
    data2 = pd.DataFrame([data], columns = ['Statement'])
    data2['Statement'] = preprocess(data2['Statement'])

    # Load all training data parts
    dfs = []
    for i in range(1, 9):
        # NOTE: Ensure you have these files in a 'dataset' directory
        dfs.append(pd.read_csv(f'dataset/Lemm_df_part_{i}.csv', encoding='latin-1'))
    df=pd.concat(dfs,ignore_index=True)
    
    df = df.dropna()
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df['Statement'])  

    new_tfidf = vectorizer.transform(data2['Statement'])
    
    predictions = model.predict(new_tfidf)
    probabilities = model.predict_proba(new_tfidf)

    Fake = round(probabilities[0][0] * 100, 1)
    Real = round(probabilities[0][1] * 100, 1)

    classification = 'Real' if predictions == [1] else 'Fake'
    datee = date.today()
    
    # Return all necessary components without printing
    return [data, classification, datee, Fake, Real]

def llm_agent_core(chat, q):
    '''LLM agent logic without output printing.'''
    search = DuckDuckGoSearchRun()
    news_tool = Tool(
        name = "fact check",
        func=search,
        description="useful for checking facts from news articles using the internet"
    )

    wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
    wikipedia_tool = Tool(
        name = "fact check wikipedia",
        func=wikipedia,
        description="useful for checking facts from news articles using the wikipedia database"
    )
    
    tool = [news_tool, wikipedia_tool]
    agent = initialize_agent(tool, chat,
                                 agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                                 verbose=False, # Suppress intermediate printouts
                                 handle_parsing_errors=True,
                                 agent_kwargs={},max_iterations=50)
    
    input_prompt = """ Here is a bullet points of claims made from a news article {statement}. You are a fact checker who needs to check these claims I gave you and
    determine if the article that contains the claims is fake or real news
    You need to use the 'fact check tool' if wanting to use search engine duckduckgo or the tool 'fact check wikipedia' if wanting to use wikipedia, IF the news_tool does not provide results for one claim, rephrase what you are searching. after 3 times, IF that does not work,
    skip to the next claim. If you still are on the same claim after 3 times, your thought needs to go on to the next claim. When you have fact checked all the claims, reflect on this and decide if the article is fake news if not then it is real news.

    In the explanation right that the Fact Claim checker has concluded if it is Real or if the article is Fake, this is important
    You need to explain in 50 words why the article is either fake or real. """
    
    # The agent.run method can still print if verbose=True (set to False above)
    return agent.run(input_prompt.format(statement=q))

@st.cache_data(show_spinner=False)
def agent_core(article):
    '''Extracts claims and runs the LLM agent without Streamlit output.'''
    q=str(article)
    varr = []
    prompt = ChatPromptTemplate.from_messages([("system", "You are an experienced fact checker. Get a few important claims from that you think should be fact checked on the internet but only write the claims and keep it concise and do not repeat claims. do not write stuff that cannot be proven on the internet {claims}")])
    chain = prompt | chat
    
    # Use list comprehension or direct join for cleaner stream handling
    claims = "".join([chunk.content for chunk in chain.stream({"claims": q})])
    
    result=llm_agent_core(chat, claims)
    return result

# =========================================================================
# === REUSABLE FULL PIPELINE (For home.py AND analytics.py) ===
# =========================================================================

def perform_full_analysis(text_input, is_link=False):
    """
    Executes the entire analysis pipeline, saves results to the DB, and returns the classification.
    Returns: The final classification ('Real' or 'Fake').
    """
    
    article_content = text_input
    
    # 1. Scraping if Link (Only scrape if link is confirmed OR if we are running in the background)
    if is_link:
        article_content = str(scrape(article_content))
    
    # 2. Check if article exists in DB
    db_result = check_db(article_content)
    
    if db_result is not False and isinstance(db_result, dict):
        return db_result['Classification'] # Return the classification from DB

    # --- FULL ANALYSIS PIPELINE START ---
    
    # Run the core ML prediction (No display)
    data, classification, datee, Fake_prob, Real_prob = predict_core(article_content) 
    
    # Run the core LLM Fact Check (No display)
    llm_result = agent_core(article_content)
    
    # Run Sentiment Analysis
    sentiment, _ = get_sentiment(article_content)

    # Run Topic Modeling
    topics = topic(article_content) 
    
    # 6. Database Insertion
    db.insert_article(
        article=article_content,
        classification=classification,
        date=datee,
        llm=llm_result,
        sentiment=sentiment,
        topic=topics
    )
    
    return classification

# =========================================================================
# === THE ACTUAL WEBSITE EXECUTION ===
# =========================================================================

st.set_page_config(
    page_title="🏠Home",
    page_icon="🕵️‍♂️",
)

st.write("# Fake News Detector 🕵️‍♂️")
text = st.text_input("Enter an Article or an Article Link here:", key="Article")
st.write('Hint💡: Try to enter as much of the news article contents as possible and to not include information that is not related to the article.')

if text:
    # 1. Determine if input is a link
    pattern = re.compile(r'(?i)\b((?:https?:(?:/{1,3}|[a-z0-9%])|[a-z0-9.\-]+[.](?:com|net|org|edu|gov|mil|aero|asia|biz|cat|coop|info|int|jobs|mobi|museum|name|post|pro|tel|travel|xxx|ac|ad|ae|af|ag|ai|al|am|an|ao|aq|ar|as|at|au|aw|ax|az|ba|bb|bd|be|bf|bg|bh|bi|bj|bm|bn|bo|br|bs|bt|bv|bw|by|bz|ca|cc|cd|cf|cg|ch|ci|ck|cl|cm|cn|co|cr|cs|cu|cv|cx|cy|cz|dd|de|dj|dk|dm|do|dz|ec|ee|eg|eh|er|es|et|eu|fi|fj|fk|fm|fo|fr|ga|gb|gd|ge|gf|gg|gh|gi|gl|gm|gn|gp|gq|gr|gs|gt|gu|gw|gy|hk|hm|hn|hr|ht|hu|id|ie|il|im|in|io|iq|ir|is|it|je|jm|jo|jp|ke|kg|kh|ki|km|kn|kp|kr|kw|ky|kz|la|lb|lc|li|lk|lr|ls|lt|lu|lv|ly|ma|mc|md|me|mg|mh|mk|ml|mm|mn|mo|mp|mq|mr|ms|mt|mu|mv|mw|mx|my|mz|na|nc|ne|nf|ng|ni|nl|no|np|nr|nu|nz|om|pa|pe|pf|pg|ph|pk|pl|pm|pn|pr|ps|pt|pw|py|qa|re|ro|rs|ru|rw|sa|sb|sc|sd|se|sg|sh|si|sj|Ja|sk|sl|sm|sn|so|sr|ss|st|su|sv|sx|sy|sz|tc|td|tf|tg|th|tj|tk|tl|tm|tn|to|tp|tr|tt|tv|tw|tz|ua|ug|uk|us|uy|uz|va|vc|ve|vg|vi|vn|vu|wf|ws|ye|yt|yu|za|zm|zw)/)(?:[^\s()<>{}\[\]]+|\([^\s()]*?\([^\s()]+\)[^\s()]*?\)|\([^\s]+?\))+(?:\([^\s()]*?\([^\s()]+\)[^\s()]*?\)|\([^\s]+?\)|[^\s`!()\[\]{};:\'".,<>?«»“”‘’])|(?:(?<!@)[a-z0-9]+(?:[.\-][a-z0-9]+)*[.](?:com|net|org|edu|gov|mil|aero|asia|biz|cat|coop|info|int|jobs|mobi|museum|name|post|pro|tel|travel|xxx|ac|ad|ae|af|ag|ai|al|am|an|ao|aq|ar|as|at|au|aw|ax|az|ba|bb|bd|be|bf|bg|bh|bi|bj|bm|bn|bo|br|bs|bt|bv|bw|by|bz|ca|cc|cd|cf|cg|ch|ci|ck|cl|cm|cn|co|cr|cs|cu|cv|cx|cy|cz|dd|de|dj|dk|dm|do|dz|ec|ee|eg|eh|er|es|et|eu|fi|fj|fk|fm|fo|fr|ga|gb|gd|ge|gf|gg|gh|gi|gl|gm|gn|gp|gq|gr|gs|gt|gu|gw|gy|hk|hm|hn|hr|ht|hu|id|ie|il|im|in|io|iq|ir|is|it|je|jm|jo|jp|ke|kg|kh|ki|km|kn|kp|kr|kw|ky|kz|la|lb|lc|li|lk|lr|ls|lt|lu|lv|ly|ma|mc|md|me|mg|mh|mk|ml|mm|mn|mo|mp|mq|mr|ms|mt|mu|mv|mw|mx|my|mz|na|nc|ne|nf|ng|ni|nl|no|np|nr|nu|nz|om|pa|pe|pf|pg|ph|pk|pl|pm|pn|pr|ps|pt|pw|py|qa|re|ro|rs|ru|rw|sa|sb|sc|sd|se|sg|sh|si|sj|Ja|sk|sl|sm|sn|so|sr|ss|st|su|sv|sx|sy|sz|tc|td|tf|tg|th|tj|tk|tl|tm|tn|to|tp|tr|tt|tv|tw|tz|ua|ug|uk|us|uy|uz|va|vc|ve|vg|vi|vn|vu|wf|ws|ye|yt|yu|za|zm|zw)\b/?(?!@)))')
    is_link = len(pattern.findall(text)) == 1

    # 2. Progress Bar
    latest_iteration = st.empty()
    bar = st.progress(0)
    for i in range(100):
        latest_iteration.text(f'Analysing Text 🔎 {i+1}%')
        bar.progress(i + 1)
        time.sleep(0.01)  
    latest_iteration.empty()
    bar.empty()

    # 3. Run full analysis pipeline (it saves the result)
    perform_full_analysis(text, is_link=is_link)
    
    # 4. Display Results (by fetching the newly saved/confirmed entry from DB)
    final_db_result = check_db(text) 
    
    if final_db_result is not False and isinstance(final_db_result, dict):
        classification = final_db_result['Classification'].upper()
        llm = final_db_result['LLM']
        topics = final_db_result['Topic']
        sentiment = final_db_result['Sentiment']
        
        sent_dict={'Positive':':green[**Positive**]','Negative':':red[**Negative**]','Neutral':'**Neutral**'}
        colour = ':green' if classification == 'REAL' else ':red'
        
        st.markdown(f'We have already classified this article and found it was {colour}[**{classification}**]')
        st.markdown('Our Large Language model has Fact-Checked the claims and found:')
        st.write(llm)
        st.markdown(f'Additionally we found that this news article with the keywords of "{topics}" has a {sent_dict[sentiment]} sentiment')

        st.markdown('**Disclaimer**⚠️ Machine Learning is not 100 percent accurate and can make mistakes')
    else:
        st.error("Error running analysis pipeline or saving data.")