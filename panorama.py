"""
Módulo de Geração de Panorâmica (panorama.py)

Contém a lógica para criar uma imagem panorâmica a partir de duas imagens.
Suporta diferentes combinações de detectores de pontos de interesse (SIFT, ORB)
e correspondentes de pontos (Brute-Force, FLANN).
"""
import cv2
import numpy as np
import time

def criar_panorama(img1, img2, detector_nome, matcher_nome):
    """
    Cria uma imagem panorâmica a partir de duas imagens usando os algoritmos especificados.

    Args:
        img1 (np.array): A imagem da esquerda.
        img2 (np.array): A imagem da direita.
        detector_nome (str): 'SIFT' ou 'ORB'.
        matcher_nome (str): 'BF' (Brute-Force) ou 'FLANN'.

    Returns:
        tuple: Uma tupla contendo a imagem panorâmica resultante e o tempo de processamento.
               Retorna (None, 0) em caso de falha.
    """
    print(f"\nProcessando com: Detector={detector_nome}, Matcher={matcher_nome}")
    start_time = time.time()

    # 1. Conversão para escala de cinza
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 2. Detecção de Pontos de Interesse
    if detector_nome == 'SIFT':
        detector = cv2.SIFT_create()
    elif detector_nome == 'ORB':
        detector = cv2.ORB_create(nfeatures=2000)
    else:
        print(f"Erro: Detector '{detector_nome}' não suportado.")
        return None, 0

    kp1, des1 = detector.detectAndCompute(gray1, None)
    kp2, des2 = detector.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        print("Erro: Não foi possível extrair descritores de uma das imagens.")
        return None, 0

    # 3. Correspondência de Pontos
    if matcher_nome == 'BF':
        # O tipo de norma depende do detector
        norm_type = cv2.NORM_L2 if detector_nome == 'SIFT' else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm_type, crossCheck=True)
        matches = matcher.match(des1, des2)
        # Ordena por distância
        matches = sorted(matches, key=lambda x: x.distance)
    
    elif matcher_nome == 'FLANN':
        # FLANN requer que os descritores sejam float32 para SIFT
        if detector_nome == 'SIFT':
            des1 = np.float32(des1)
            des2 = np.float32(des2)
            # Configurações para SIFT
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        else: # ORB
            # Configurações para ORB
            FLANN_INDEX_LSH = 6
            index_params = dict(algorithm=FLANN_INDEX_LSH,
                                table_number=6,
                                key_size=12,
                                multi_probe_level=1)
        
        search_params = dict(checks=50)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        # Usar k-NN para encontrar os 2 melhores matches para cada descritor
        knn_matches = matcher.knnMatch(des1, des2, k=2)

        # Aplicar o teste de razão de Lowe para filtrar bons matches
        matches = []
        for m, n in knn_matches:
            if m.distance < 0.75 * n.distance:
                matches.append(m)
    else:
        print(f"Erro: Matcher '{matcher_nome}' não suportado.")
        return None, 0

    print(f"Pontos correspondentes encontrados: {len(matches)}")

    # Mínimo de correspondências para calcular a homografia
    MIN_MATCH_COUNT = 10
    if len(matches) < MIN_MATCH_COUNT:
        print("Não há correspondências suficientes para criar a panorâmica.")
        return None, 0

    # 4. Cálculo da Homografia
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if M is None:
        print("Erro ao calcular a matriz de homografia.")
        return None, 0

    # 5. Warping (Transformação) da Imagem
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Aplica a transformação de perspectiva na imagem da direita (img2) para alinhá-la com a da esquerda (img1)
    # A largura da imagem resultante precisa ser a soma das larguras das duas imagens
    # A altura é a maior entre as duas
    result_width = w1 + w2
    result_height = max(h1, h2)

    # A imagem da direita (img2) é a que será "movida"
    # A imagem da esquerda (img1) é a referência
    # A homografia 'M' mapeia pontos de img1 para img2. Para fazer o warp de img2 para o plano de img1, precisamos da inversa.
    # No entanto, a abordagem mais comum é fazer o warp da imagem da direita para o plano da esquerda.
    # Vamos ajustar a homografia para transladar a imagem da esquerda e depois juntar.
    
    # A homografia M mapeia pontos de img1 para img2.
    # Para costurar img1 em img2, precisamos fazer o warp de img1.
    # A imagem final terá a largura de img1 + img2
    result = cv2.warpPerspective(img1, M, (w1 + w2, h1))
    
    # Copia a imagem da direita (img2) para a parte esquerda da imagem resultante
    # A imagem da direita (img2) é a imagem de "destino"
    # A imagem da esquerda (img1) é a que sofre o warp
    # Vamos inverter a lógica para um resultado mais intuitivo: costurar a direita na esquerda.
    
    # Mapeia pontos de img2 (direita) para img1 (esquerda)
    src_pts_rev = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts_rev = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    M_rev, mask_rev = cv2.findHomography(src_pts_rev, dst_pts_rev, cv2.RANSAC, 5.0)

    # Faz o warp da imagem da direita para o plano da imagem da esquerda
    result = cv2.warpPerspective(img2, M_rev, (w1 + w2, h1))
    
    # Copia a imagem da esquerda para a imagem resultante
    result[0:h1, 0:w1] = img1

    end_time = time.time()
    processing_time = end_time - start_time
    print(f"Tempo de processamento: {processing_time:.4f} segundos.")

    # 6. Remoção de bordas pretas (cropping)
    gray_result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_result, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Encontra o maior contorno que corresponde à área da imagem
        max_area = 0
        best_rect = (0,0,0,0)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w*h > max_area:
                max_area = w*h
                best_rect = (x, y, w, h)
        
        # Recorta a imagem
        x, y, w, h = best_rect
        final_result = result[y:y+h, x:x+w]
        return final_result, processing_time

    return result, processing_time
