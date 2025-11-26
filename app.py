"""
Intelligent Call Center Analytics Dashboard

This Streamlit application provides call center analytics by:
1. Generating dummy call audio files for testing
2. Transcribing audio using OpenAI's Whisper
3. Analyzing sentiment using VADER
4. Performing compliance checks
"""

import os
import tempfile
from pathlib import Path

import streamlit as st
from gtts import gTTS
import whisper
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Initialize VADER sentiment analyzer
@st.cache_resource
def get_sentiment_analyzer():
    """Initialize and cache the VADER sentiment analyzer."""
    return SentimentIntensityAnalyzer()


# Load Whisper model (cached for performance)
@st.cache_resource
def load_whisper_model(model_name: str = "base"):
    """Load and cache the Whisper model."""
    return whisper.load_model(model_name)


def generate_dummy_call_audio(output_path: str) -> str:
    """
    Generate a fake call audio file simulating a customer complaining about billing.
    
    Args:
        output_path: Path where the audio file will be saved.
        
    Returns:
        Path to the generated audio file.
    """
    # Simulate a customer call with billing complaint
    customer_text = """
    Hello, I am calling about my recent bill. 
    I am extremely frustrated and upset with the charges on my account. 
    This is unacceptable. I have been overcharged for the third time this month.
    I demand an explanation and a refund immediately. 
    This is terrible service and I am very angry about this situation.
    Your company has been nothing but disappointing.
    """
    
    agent_text = """
    Thank you for calling our support center. 
    I sincerely apologize for the inconvenience. 
    Let me look into your account right away.
    I understand your frustration and I will do my best to resolve this issue.
    Thank you for your patience.
    """
    
    # Combine the conversation
    full_conversation = f"Customer says: {customer_text} Agent responds: {agent_text}"
    
    # Generate audio using gTTS
    tts = gTTS(text=full_conversation, lang='en', slow=False)
    tts.save(output_path)
    
    return output_path


def transcribe_audio(audio_path: str, model) -> str:
    """
    Transcribe audio file to text using Whisper.
    
    Args:
        audio_path: Path to the audio file.
        model: Loaded Whisper model.
        
    Returns:
        Transcribed text.
    """
    result = model.transcribe(audio_path)
    return result["text"]


def analyze_sentiment(text: str, analyzer: SentimentIntensityAnalyzer) -> dict:
    """
    Analyze sentiment of the given text using VADER.
    
    Args:
        text: Text to analyze.
        analyzer: VADER sentiment analyzer instance.
        
    Returns:
        Dictionary containing sentiment scores including compound score.
    """
    scores = analyzer.polarity_scores(text)
    return scores


def check_compliance(transcript: str) -> dict:
    """
    Perform compliance checks on the transcript.
    
    Args:
        transcript: The call transcript text.
        
    Returns:
        Dictionary containing compliance check results.
    """
    transcript_lower = transcript.lower()
    
    compliance_results = {
        "said_thank_you": "thank you" in transcript_lower,
        "said_sorry": "sorry" in transcript_lower or "apologize" in transcript_lower,
        "offered_help": "help" in transcript_lower or "assist" in transcript_lower,
        "professional_greeting": "hello" in transcript_lower or "calling" in transcript_lower,
    }
    
    return compliance_results


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Intelligent Call Center Analytics",
        page_icon="📞",
        layout="wide"
    )
    
    st.title("📞 Intelligent Call Center Analytics Dashboard")
    st.markdown("---")
    
    # Sidebar for model configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        whisper_model = st.selectbox(
            "Whisper Model",
            options=["tiny", "base", "small", "medium"],
            index=1,
            help="Larger models are more accurate but slower"
        )
        st.markdown("---")
        st.markdown("""
        ### How to use:
        1. Click **Generate Dummy Call** to create a test audio
        2. Or upload your own audio file
        3. Click **Analyze Call** to process
        """)
    
    # Initialize session state
    if "generated_audio_path" not in st.session_state:
        st.session_state.generated_audio_path = None
    
    # Step 1: Generate Dummy Call
    st.header("Step 1: Generate or Upload Audio")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎤 Generate Dummy Call")
        if st.button("Generate Dummy Call", type="primary"):
            with st.spinner("Generating dummy call audio..."):
                # Create temporary file for the audio
                temp_dir = tempfile.gettempdir()
                audio_path = os.path.join(temp_dir, "dummy_call.mp3")
                generate_dummy_call_audio(audio_path)
                st.session_state.generated_audio_path = audio_path
                st.success("✅ Dummy call audio generated!")
        
        # Show download button if audio was generated
        if st.session_state.generated_audio_path and os.path.exists(st.session_state.generated_audio_path):
            with open(st.session_state.generated_audio_path, "rb") as audio_file:
                st.download_button(
                    label="📥 Download Generated Audio",
                    data=audio_file,
                    file_name="dummy_call.mp3",
                    mime="audio/mpeg"
                )
                st.audio(st.session_state.generated_audio_path, format="audio/mp3")
    
    with col2:
        st.subheader("📁 Upload Audio File")
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=["mp3", "wav", "m4a", "ogg", "flac"],
            help="Upload a recorded call audio file"
        )
        
        if uploaded_file is not None:
            st.audio(uploaded_file, format=uploaded_file.type)
    
    st.markdown("---")
    
    # Step 2: Analyze the audio
    st.header("Step 2: Analyze Call")
    
    # Determine which audio to use
    audio_to_analyze = None
    if uploaded_file is not None:
        audio_to_analyze = uploaded_file
    elif st.session_state.generated_audio_path and os.path.exists(st.session_state.generated_audio_path):
        audio_to_analyze = st.session_state.generated_audio_path
    
    if audio_to_analyze:
        if st.button("🔍 Analyze Call", type="primary"):
            with st.spinner("Loading Whisper model..."):
                model = load_whisper_model(whisper_model)
            
            with st.spinner("Transcribing audio..."):
                # Handle uploaded file vs path
                if hasattr(audio_to_analyze, 'read'):
                    # Save uploaded file temporarily
                    temp_dir = tempfile.gettempdir()
                    temp_audio_path = os.path.join(temp_dir, "uploaded_audio.mp3")
                    with open(temp_audio_path, "wb") as f:
                        f.write(audio_to_analyze.getbuffer())
                    transcript = transcribe_audio(temp_audio_path, model)
                else:
                    transcript = transcribe_audio(audio_to_analyze, model)
            
            st.markdown("---")
            
            # Step 3: Display Results
            st.header("📊 Analysis Results")
            
            # Get sentiment analyzer
            sentiment_analyzer = get_sentiment_analyzer()
            
            # Analyze sentiment
            sentiment_scores = analyze_sentiment(transcript, sentiment_analyzer)
            compound_score = sentiment_scores["compound"]
            
            # Check if customer is angry
            if compound_score < -0.3:
                st.error("🚨 **ALERT: ANGRY CUSTOMER** 🚨")
                st.markdown(
                    """
                    <div style="background-color: #ff4444; padding: 20px; border-radius: 10px; text-align: center;">
                        <h1 style="color: white; margin: 0;">⚠️ ALERT: ANGRY CUSTOMER ⚠️</h1>
                        <p style="color: white; font-size: 18px;">Immediate attention required!</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.markdown("")
            
            # Display results in columns
            result_col1, result_col2 = st.columns([2, 1])
            
            with result_col1:
                st.subheader("📝 Transcript")
                st.text_area(
                    "Call Transcript",
                    value=transcript,
                    height=200,
                    disabled=True,
                    label_visibility="collapsed"
                )
            
            with result_col2:
                st.subheader("📈 Sentiment Score")
                
                # Display compound score with color coding
                if compound_score >= 0.05:
                    sentiment_label = "Positive 😊"
                    score_color = "green"
                elif compound_score <= -0.05:
                    sentiment_label = "Negative 😠"
                    score_color = "red"
                else:
                    sentiment_label = "Neutral 😐"
                    score_color = "gray"
                
                st.metric(
                    label="Compound Score",
                    value=f"{compound_score:.2f}",
                    delta=sentiment_label
                )
                
                st.progress((compound_score + 1) / 2)  # Normalize to 0-1
                
                st.markdown("**Detailed Scores:**")
                st.write(f"- Positive: {sentiment_scores['pos']:.2f}")
                st.write(f"- Negative: {sentiment_scores['neg']:.2f}")
                st.write(f"- Neutral: {sentiment_scores['neu']:.2f}")
            
            # Compliance Check
            st.markdown("---")
            st.subheader("✅ Compliance Check")
            
            compliance = check_compliance(transcript)
            
            compliance_cols = st.columns(4)
            
            with compliance_cols[0]:
                if compliance["said_thank_you"]:
                    st.success("✅ Said 'Thank You'")
                else:
                    st.error("❌ Did not say 'Thank You'")
            
            with compliance_cols[1]:
                if compliance["said_sorry"]:
                    st.success("✅ Apologized")
                else:
                    st.warning("⚠️ Did not apologize")
            
            with compliance_cols[2]:
                if compliance["offered_help"]:
                    st.success("✅ Offered Help")
                else:
                    st.warning("⚠️ Did not offer help")
            
            with compliance_cols[3]:
                if compliance["professional_greeting"]:
                    st.success("✅ Professional Greeting")
                else:
                    st.warning("⚠️ No greeting detected")
    else:
        st.info("👆 Please generate a dummy call or upload an audio file to analyze.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: gray;">
            <p>Intelligent Call Center Analytics Dashboard | Built with Streamlit, Whisper, and VADER</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
