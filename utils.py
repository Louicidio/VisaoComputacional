"""
Módulo Utilitário (utils.py)

Responsável por funções auxiliares, como:
- Carregamento de imagens.
- Salvamento de resultados.
- Geração do relatório em PDF.
"""
import cv2
import os
from fpdf import FPDF
from datetime import datetime

def carregar_imagens(path1, path2, grayscale=False):
    """
    Carrega duas imagens do disco.

    Args:
        path1 (str): Caminho para a primeira imagem.
        path2 (str): Caminho para a segunda imagem.
        grayscale (bool): Se True, carrega as imagens em escala de cinza.

    Returns:
        tuple: Uma tupla contendo as duas imagens (e suas versões em cinza, se aplicável).
               Retorna (None, None, None, None) se alguma imagem não for encontrada.
    """
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)

    if img1 is None or img2 is None:
        print(f"Erro: Não foi possível carregar uma ou ambas as imagens.")
        print(f"Verifique os caminhos: '{path1}' e '{path2}'")
        return None, None, None, None

    if grayscale:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        return img1, img2, gray1, gray2
    
    return img1, img2

def salvar_imagem(diretorio, nome_arquivo, imagem):
    """
    Salva uma imagem no diretório especificado.

    Args:
        diretorio (str): O diretório onde a imagem será salva.
        nome_arquivo (str): O nome do arquivo para a imagem.
        imagem (np.array): A imagem a ser salva.
    """
    if not os.path.exists(diretorio):
        os.makedirs(diretorio)
    caminho = os.path.join(diretorio, nome_arquivo)
    cv2.imwrite(caminho, imagem)
    print(f"Imagem salva em: {caminho}")

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, 'Relatório de Análise - Geração de Panorâmica', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Página {self.page_no()}', 0, 0, 'C')

def gerar_relatorio_pdf(caminho_relatorio, dados_comparativos, imagens_originais, caminhos_resultados, respostas):
    """
    Gera um relatório completo em PDF.

    Args:
        caminho_relatorio (str): Caminho completo para salvar o PDF.
        dados_comparativos (dict): Dicionário com os tempos de execução.
        imagens_originais (list): Lista com os caminhos das imagens originais.
        caminhos_resultados (dict): Dicionário com os caminhos das imagens de resultado.
        respostas (dict): Dicionário com as respostas para as questões teóricas.
    """
    pdf = PDF()
    pdf.add_page()

    # Título
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Análise Comparativa de Algoritmos para Geração de Panorâmica', 0, 1, 'C')
    pdf.set_font('Arial', '', 10)
    pdf.cell(0, 10, f"Gerado em: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}", 0, 1, 'C')
    pdf.ln(10)

    # Imagens Originais
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '1. Imagens Originais', 0, 1)
    pdf.image(imagens_originais[0], x=10, y=pdf.get_y(), w=80)
    pdf.image(imagens_originais[1], x=110, y=pdf.get_y(), w=80)
    pdf.ln(60) # Espaço para as imagens

    # Resultados das Panorâmicas
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '2. Imagens Panorâmicas Geradas', 0, 1)
    
    y_atual = pdf.get_y()
    for i, (label, caminho) in enumerate(caminhos_resultados.items()):
        if os.path.exists(caminho):
            pdf.set_font('Arial', 'I', 10)
            pdf.cell(0, 10, f"   - {label.replace('_', ' + ')}", 0, 1)
            pdf.image(caminho, x=None, y=None, w=180)
            pdf.ln(2)
        else:
            pdf.cell(0, 10, f"   - Imagem para {label} não encontrada.", 0, 1)
    
    pdf.add_page()
    # Tabela Comparativa
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '3. Tabela Comparativa de Desempenho', 0, 1)
    pdf.ln(5)

    pdf.set_font('Arial', 'B', 10)
    pdf.cell(60, 10, 'Combinação', 1)
    pdf.cell(40, 10, 'Tempo (s)', 1)
    pdf.cell(90, 10, 'Análise de Qualidade', 1)
    pdf.ln()

    pdf.set_font('Arial', '', 10)
    qualidade = {
        "ORB_BF": "Rápido, mas pode apresentar mais artefatos. Ideal para prototipagem.",
        "ORB_FLANN": "Muito rápido. A qualidade depende da configuração do FLANN. Bom para tempo real.",
        "SIFT_BF": "Boa qualidade, mas mais lento que ORB. Robusto a mudanças de escala e rotação.",
        "SIFT_FLANN": "Melhor equilíbrio entre qualidade e velocidade. Padrão ouro para muitas aplicações."
    }
    for label, tempo in dados_comparativos.items():
        pdf.cell(60, 10, label.replace('_', ' + '), 1)
        pdf.cell(40, 10, f"{tempo:.4f}", 1)
        # Usando multi_cell para quebrar a linha
        x = pdf.get_x()
        y = pdf.get_y()
        pdf.multi_cell(90, 10, qualidade.get(label, "N/A"), 1, 'L')
        pdf.set_xy(x + 90, y) # Reposiciona para a próxima linha da tabela
        pdf.ln()


    # Respostas às Questões
    pdf.add_page()
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '4. Análise Teórica', 0, 1)
    pdf.ln(5)

    for titulo, resposta in respostas.items():
        pdf.set_font('Arial', 'B', 11)
        pdf.multi_cell(0, 10, titulo)
        pdf.set_font('Arial', '', 10)
        # Remove a formatação Markdown (negrito) para evitar problemas de quebra de linha no FPDF
        resposta_limpa = resposta.replace('**', '')
        pdf.multi_cell(0, 7, resposta_limpa)
        pdf.ln(5)

    pdf.output(caminho_relatorio, 'F')
    print(f"\nRelatório PDF gerado com sucesso em: {caminho_relatorio}")
