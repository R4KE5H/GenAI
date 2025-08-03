import moviepy.editor as mp
import speech_recognition as sr
from os import path
from transformers import pipeline

# convert video to audio
video_file = r"D:\Python project\videoplayback.mp4"
audio_file = ".\extracted_audio.wav"

video = mp.VideoFileClip(video_file)
audio = video.audio
audio.write_audiofile(audio_file)


#covert audio to text

r = sr.Recognizer()
AUDIO_FILE = path.join(path.dirname(path.realpath(__file__)), "extracted_audio.wav")

with sr.AudioFile(AUDIO_FILE) as source:
    audio = r.record(source) # read the entire audio file

try:
    # Use the offline CMU Sphinx recognizer
    text = r.recognize_sphinx(audio)
    print("Sphinx thinks you said: " + text)
except sr.UnknownValueError:
    print("Sphinx could not understand audio")
except sr.RequestError as e:
    print("Sphinx error; {0}".format(e))



#Summarization



def summarize_text(text_to_summarize):
    print("Summarizing text... (This might take a moment on CPU)")
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
    # You can adjust min_length and max_length for the summary
    summary = summarizer(text_to_summarize, max_length=150, min_length=30, do_sample=False)
    return summary[0]['summary_text']

def analyze_state_and_suggest(text_to_analyze):
    print("Analyzing emotional state... (This might take a moment on CPU)")
    # Using an emotion classification model. This model classifies text into
    # categories like 'anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise'.
    classifier = pipeline("sentiment-analysis", model="j-hartmann/emotion-english-distilroberta-base")
    
    # Get the classification results
    results = classifier(text_to_analyze)
    
    # The result is a list of dictionaries, take the first one
    main_emotion = results[0]['label']
    confidence = results[0]['score']

    print(f"\nDetected primary emotion: {main_emotion} (Confidence: {confidence:.2f})")

    # Simple logic to suggest based on detected emotion
    if main_emotion in ['sadness', 'anger', 'fear', 'disgust'] and confidence > 0.7:
        return "Based on the detected strong negative emotions, it might be beneficial to consult a doctor or a mental health professional."
    elif main_emotion == 'neutral' or (main_emotion == 'joy' and confidence < 0.6):
        return "The text suggests a neutral or mildly positive state. Perhaps a yoga session or mindfulness exercises could help maintain well-being or gently uplift mood."
    elif main_emotion == 'joy' and confidence >= 0.6:
        return "The text indicates a positive and joyful state! Keep up the good work and consider a relaxing yoga session to maintain balance."
    elif main_emotion == 'surprise': # Surprise can be positive or negative, hard to tell without more context
        return "The text expresses surprise. Depending on the context, a yoga session could help manage any associated stress or excitement."
    else:
        return "The emotional state is a bit ambiguous. Consider a general well-being activity like a yoga session, or reflect further on your feelings."


if __name__ == "__main__":
    print("-" * 50)

    user_input = text
    # user_input = "She felt a surge of pure joy as she watched the sun set, its vibrant colors painting the sky. A wide smile spread across her face, a true reflection of the happiness bubbling within her."
    # user_input = "A heavy sadness weighed on him, a dark cloud obscuring the light from his day. His shoulders slumped, and he stared out the window with a vacant expression, the world outside feeling a million miles away."

    if not user_input.strip():
        print("No text entered. Exiting.")
    else:
        # 1. Summarize the text
        print("\n--- Summarizing your text ---")
        summarized_text = summarize_text(user_input)
        print("Summary:")
        print(summarized_text)

        # 2. Analyze the state and suggest action
        print("\n--- Analyzing your emotional state ---")
        suggestion = analyze_state_and_suggest(user_input)
        print("\nRecommendation:")
        print(suggestion)
