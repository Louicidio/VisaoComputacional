"""
Módulo de Controle Gestual (gesture_control.py)

Implementa o controle de slides por gestos da mão, utilizando
o fluxo óptico de Lucas-Kanade para detectar movimento.
"""
import cv2
import numpy as np
import pyautogui
import time

def iniciar_controle_gestual():
    """
    Inicia a captura da webcam para controle de slides por gestos.
    - Movimento para a direita: simula a tecla 'seta para a direita'.
    - Movimento para a esquerda: simula a tecla 'seta para a esquerda'.
    """
    # Desabilitar o fail-safe do pyautogui para não interromper com o mouse no canto
    pyautogui.FAILSAFE = False
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro: Não foi possível acessar a webcam.")
        return

    # Parâmetros para o detector de cantos ShiTomasi
    feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)

    # Parâmetros para o fluxo óptico de Lucas-Kanade
    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )

    # Cores aleatórias para desenhar os rastros
    color = np.random.randint(0, 255, (100, 3))

    # Captura o primeiro frame e encontra cantos nele
    ret, old_frame = cap.read()
    if not ret:
        print("Erro: Não foi possível ler o frame da webcam.")
        cap.release()
        return
        
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)

    # Cria uma máscara para desenhar os rastros
    mask = np.zeros_like(old_frame)

    # Variáveis para detecção de gestos
    last_gesture_time = time.time()
    gesture_cooldown = 2  # Segundos de cooldown entre gestos
    movement_threshold = 10 # Limiar de movimento horizontal para detectar um gesto

    print("\nIniciando Controle Gestual. Pressione 'q' para sair.")
    print("Posicione sua mão na frente da câmera e mova para a esquerda ou direita.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if p0 is not None and len(p0) > 0:
            # Calcula o fluxo óptico
            p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

            # Seleciona os bons pontos
            good_new = p1[st == 1]
            good_old = p0[st == 1]

            # Análise de movimento
            if len(good_new) > 0 and (time.time() - last_gesture_time > gesture_cooldown):
                # Calcula o deslocamento médio horizontal
                dx = np.mean(good_new[:, 0] - good_old[:, 0])

                if dx > movement_threshold:
                    print("Gesto detectado: Direita")
                    pyautogui.press('right')
                    last_gesture_time = time.time()
                    # Reinicia os pontos para evitar drift
                    p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)
                    mask = np.zeros_like(old_frame) # Limpa os rastros
                elif dx < -movement_threshold:
                    print("Gesto detectado: Esquerda")
                    pyautogui.press('left')
                    last_gesture_time = time.time()
                    # Reinicia os pontos
                    p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)
                    mask = np.zeros_like(old_frame) # Limpa os rastros

            # Desenha os rastros
            for i, (new, old) in enumerate(zip(good_new, good_old)):
                a, b = new.ravel()
                c, d = old.ravel()
                mask = cv2.line(mask, (int(a), int(b)), (int(c), int(d)), color[i].tolist(), 2)
                frame = cv2.circle(frame, (int(a), int(b)), 5, color[i].tolist(), -1)
            
            img = cv2.add(frame, mask)
            
            # Atualiza os pontos para o próximo frame
            p0 = good_new.reshape(-1, 1, 2)
        else:
            # Se não houver pontos, detecta novos
            p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)
            img = frame


        # Exibe o resultado
        cv2.imshow('Controle Gestual - Pressione "q" para sair', img)

        # Atualiza o frame anterior
        old_gray = frame_gray.copy()

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    print("Encerrando controle gestual.")
    cap.release()
    cv2.destroyAllWindows()
    # Reabilitar o fail-safe ao sair
    pyautogui.FAILSAFE = True
