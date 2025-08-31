import speech_recognition as sr

def speechToText():
    r = sr.Recognizer()
    try:
        with sr.Microphone(device_index=0) as source:  # Use 0 for default mic
            print('Listening...')
            r.pause_threshold = 1
            audio = r.listen(source)
        print('Recognizing...')
        query = r.recognize_google(audio, language='en-in')
        print(f'User said: {query}\n')
        return query
    except sr.UnknownValueError:
        print("Sorry, could not understand the audio.")
    except sr.RequestError:
        print("Could not request results; check your internet connection.")
    except Exception as e:
        print(f"Error: {e}")

speechToText()