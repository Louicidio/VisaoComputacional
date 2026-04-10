"""
Trabalho Prático de Visão Computacional
---------------------------------------

Script principal com interface gráfica (GUI) usando Tkinter.

Funcionalidades:
1. Geração de Imagem Panorâmica:
   - Combina duas imagens para criar uma panorâmica.
   - Compara 4 combinações de algoritmos (SIFT/ORB + BF/FLANN).
   - Gera um relatório em PDF com os resultados e análises.

2. Controle de Slides por Gestos:
   - Utiliza a webcam para detectar gestos de mão (esquerda/direita).
   - Simula as teclas de seta para controlar uma apresentação de slides.
"""
import os
import cv2
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from panorama import criar_panorama
from gesture_control import iniciar_controle_gestual
from utils import carregar_imagens, salvar_imagem, gerar_relatorio_pdf

# --- Configurações ---
DIR_IMAGENS = "imagens"
DIR_RESULTADOS = "resultados"
RELATORIO_NOME = "relatorio_panorama.pdf"

def executar_geracao_panoramica(img_path1, img_path2, text_area):
    """
    Orquestra todo o processo de geração e comparação das panorâmicas em uma thread separada.
    """
    def run():
        if not img_path1 or not img_path2:
            messagebox.showerror("Erro", "Por favor, selecione as duas imagens (esquerda e direita).")
            return

        text_area.insert(tk.END, "--- Iniciando Geração de Panorâmicas e Relatório ---\n")
        text_area.see(tk.END)

        # 1. Carregar imagens
        img_esq, img_dir = carregar_imagens(img_path1, img_path2)
        if img_esq is None:
            messagebox.showerror("Erro", f"Não foi possível carregar as imagens.\nVerifique os caminhos.")
            text_area.insert(tk.END, "Processo interrompido.\n")
            text_area.see(tk.END)
            return

        # Combinações de algoritmos a serem testadas
        combinacoes = {
            "ORB_BF": ("ORB", "BF"),
            "ORB_FLANN": ("ORB", "FLANN"),
            "SIFT_BF": ("SIFT", "BF"),
            "SIFT_FLANN": ("SIFT", "FLANN"),
        }

        dados_comparativos = {}
        caminhos_resultados = {}

        # 2. Executar cada combinação
        for label, (detector, matcher) in combinacoes.items():
            text_area.insert(tk.END, f"\nProcessando com: {label.replace('_', ' + ')}...\n")
            text_area.see(tk.END)
            
            resultado, tempo = criar_panorama(img_esq.copy(), img_dir.copy(), detector, matcher)
            
            if resultado is not None:
                dados_comparativos[label] = tempo
                nome_arquivo = f"panorama_{label}.jpg"
                caminho_arquivo = os.path.join(DIR_RESULTADOS, nome_arquivo)
                salvar_imagem(DIR_RESULTADOS, nome_arquivo, resultado)
                caminhos_resultados[label] = caminho_arquivo
                
                text_area.insert(tk.END, f"  -> Sucesso! Tempo: {tempo:.4f}s. Salvo em: {caminho_arquivo}\n")
                text_area.see(tk.END)

                # Exibir resultado (opcional, pode poluir a tela)
                # cv2.imshow(f"Resultado - {label.replace('_', ' + ')}", resultado)
                # cv2.waitKey(1000)
            else:
                text_area.insert(tk.END, f"  -> Falha ao gerar panorâmica para {label}.\n")
                text_area.see(tk.END)
        
        # cv2.destroyAllWindows()

        # 3. Gerar Relatório em PDF
        if not dados_comparativos:
            messagebox.showwarning("Aviso", "Nenhuma panorâmica foi gerada com sucesso. Relatório não será criado.")
            text_area.insert(tk.END, "\nNenhuma panorâmica gerada. Relatório não criado.\n")
            text_area.see(tk.END)
            return

        respostas_teoricas = {
            "1. Para sistemas com baixo consumo de recursos (mobile, robôs), qual algoritmo usar e por quê?":
            "A combinação **ORB + BF (ou FLANN)** é a mais indicada. \n\n"
            "**Justificativa:** O ORB é um detector de pontos de interesse muito mais rápido e computacionalmente mais leve que o SIFT, pois é baseado no FAST e BRIEF. Ele não é patenteado, o que é uma vantagem para uso comercial. Embora seja menos robusto a grandes variações de escala e rotação em comparação com o SIFT, seu desempenho é excelente para aplicações em tempo real e em dispositivos com hardware limitado, onde a velocidade e o baixo consumo de energia são cruciais.",

            "2. Para processar grandes volumes de dados (Big Data), qual abordagem usar e por quê?":
            "A abordagem recomendada é **ORB + FLANN**. \n\n"
            "**Justificativa:** Em um cenário de Big Data, a velocidade de processamento é o fator mais crítico. O ORB é o detector mais rápido. O FLANN (Fast Library for Approximate Nearest Neighbors) é um correspondente otimizado para grandes conjuntos de dados, sendo significativamente mais rápido que o Brute-Force, especialmente com um grande número de descritores. A combinação permite processar um volume massivo de imagens de forma muito mais eficiente do que as alternativas com SIFT.",

            "3. Para obter a melhor qualidade possível, qual combinação usar e por quê?":
            "A combinação que tende a oferecer a melhor qualidade é **SIFT + FLANN**. \n\n"
            "**Justificativa:** O SIFT (Scale-Invariant Feature Transform) é altamente robusto a variações de escala, rotação, iluminação e perspectiva. Ele geralmente detecta pontos de interesse mais estáveis e descritores mais discriminativos, resultando em uma correspondência mais precisa e, consequentemente, uma homografia de maior qualidade. Isso leva a uma imagem panorâmica com menos artefatos e desalinhamentos. O FLANN é usado como correspondente por ser uma otimização sobre o Brute-Force, mantendo a alta qualidade das correspondências do SIFT com um ganho de performance."
        }

        caminho_relatorio_final = os.path.join(DIR_RESULTADOS, RELATORIO_NOME)
        gerar_relatorio_pdf(
            caminho_relatorio_final,
            dados_comparativos,
            [img_path1, img_path2],
            caminhos_resultados,
            respostas_teoricas
        )
        text_area.insert(tk.END, f"\nRelatório PDF gerado com sucesso em: {caminho_relatorio_final}\n")
        text_area.see(tk.END)
        messagebox.showinfo("Sucesso", f"Processo concluído! Relatório salvo em:\n{caminho_relatorio_final}")

    # Executa a função 'run' em uma nova thread para não bloquear a GUI
    thread = threading.Thread(target=run)
    thread.start()

def iniciar_controle_gestual_thread(text_area):
    def run():
        text_area.insert(tk.END, "\n--- Iniciando Controle de Slides por Gestos ---\n")
        text_area.insert(tk.END, "Abra sua apresentação e posicione a mão na câmera.\n")
        text_area.insert(tk.END, "Pressione 'q' na janela da câmera para sair.\n")
        text_area.see(tk.END)
        try:
            iniciar_controle_gestual()
            text_area.insert(tk.END, "Controle gestual encerrado.\n")
        except Exception as e:
            messagebox.showerror("Erro no Controle Gestual", f"Ocorreu um erro: {e}")
            text_area.insert(tk.END, f"Erro no controle gestual: {e}\n")
        text_area.see(tk.END)

    thread = threading.Thread(target=run)
    thread.start()

def criar_gui():
    """
    Cria e configura a interface gráfica principal com Tkinter.
    """
    root = tk.Tk()
    root.title("Assistente de Visão Computacional")
    root.geometry("700x500") # Ajustei a altura

    # --- Frame para Panorâmica ---
    pano_frame = tk.LabelFrame(root, text="1. Geração de Panorâmica", padx=10, pady=10)
    pano_frame.pack(padx=10, pady=10, fill="x")

    # Caminhos fixos para as imagens
    caminho_img_esq = os.path.join(DIR_IMAGENS, "esquerda.jpeg")
    caminho_img_dir = os.path.join(DIR_IMAGENS, "direita.jpeg")

    # Rótulo informativo
    info_label = tk.Label(pano_frame, text=f"Usando imagens:\n{caminho_img_esq}\n{caminho_img_dir}")
    info_label.pack(pady=5)

    # Botão para gerar
    run_pano_btn = tk.Button(pano_frame, text="Gerar Panorâmica e Relatório", 
                             command=lambda: executar_geracao_panoramica(caminho_img_esq, caminho_img_dir, text_area))
    run_pano_btn.pack(pady=10)


    # --- Frame para Controle Gestual ---
    gesture_frame = tk.LabelFrame(root, text="2. Controle de Slides por Gestos", padx=10, pady=10)
    gesture_frame.pack(padx=10, pady=10, fill="x")

    run_gesture_btn = tk.Button(gesture_frame, text="Iniciar Controle por Gestos",
                                 command=lambda: iniciar_controle_gestual_thread(text_area))
    run_gesture_btn.pack(pady=5)

    # --- Área de Log/Status ---
    log_frame = tk.LabelFrame(root, text="Log de Atividades", padx=10, pady=10)
    log_frame.pack(padx=10, pady=10, fill="both", expand=True)

    text_area = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, width=80, height=15)
    text_area.pack(fill="both", expand=True)
    text_area.insert(tk.END, "Bem-vindo! Selecione uma opção para começar.\n")

    root.mainloop()


if __name__ == "__main__":
    # Verifica se os diretórios existem, se não, cria
    if not os.path.exists(DIR_IMAGENS):
        os.makedirs(DIR_IMAGENS)
    
    if not os.path.exists(DIR_RESULTADOS):
        os.makedirs(DIR_RESULTADOS)

    criar_gui()
