import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)
video = cv2.VideoCapture("sucbacat.mp4")

mostrar_video = True


def dedos_levantados(hand_landmarks, hand_label):
    dedos = []

    # Pulgar
    # Si es mano derecha, el pulgar levantado suele quedar hacia la izquierda en pantalla
    if hand_label == "Right":
        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
            dedos.append(1)
        else:
            dedos.append(0)
    else:
        if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x:
            dedos.append(1)
        else:
            dedos.append(0)

    # Índice, medio, anular y meñique
    tips = [8, 12, 16, 20]

    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            dedos.append(1)
        else:
            dedos.append(0)

    return dedos


while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesto = "Sin mano"

    hay_mano_cerrada = False
    hay_mano_abierta = False

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            hand_label = handedness.classification[0].label

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            dedos = dedos_levantados(hand_landmarks, hand_label)
            cantidad_dedos = sum(dedos)

            if cantidad_dedos <= 1:
                hay_mano_cerrada = True

            elif cantidad_dedos >= 4:
                hay_mano_abierta = True

            cv2.putText(
                frame,
                f"{hand_label}: {cantidad_dedos} dedos",
                (
                    int(hand_landmarks.landmark[0].x * frame.shape[1]),
                    int(hand_landmarks.landmark[0].y * frame.shape[0]) - 20
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    # Regla principal:
    # Con que una mano esté cerrada, se muestra el video.
    if hay_mano_cerrada:
        mostrar_video = True
        gesto = "Una mano cerrada - Video visible"

    elif hay_mano_abierta:
        mostrar_video = False
        gesto = "Mano abierta - Video oculto"

    cv2.putText(
        frame,
        gesto,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Camara - Control por gestos", frame)

    if mostrar_video:
        ret_video, frame_video = video.read()

        if not ret_video:
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_video, frame_video = video.read()

        if ret_video:
            frame_video = cv2.resize(frame_video, (1280, 720))
            cv2.imshow("Video", frame_video)

    else:
        try:
            cv2.destroyWindow("Video")
        except:
            pass

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
video.release()
cv2.destroyAllWindows()