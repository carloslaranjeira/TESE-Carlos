"""Janela de ajuda (estilo HALCON/HDevelop) com abas Ferramentas e Funções.

Cada item da lista abre a sua secção no lado direito. Ferramentas: HTML no
dicionário FERRAMENTAS. Funções: geradas do catálogo (catalogo_funcoes) por
grupos, com as variáveis de chamada e as NOTAS de cada uma.
"""
from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QLineEdit,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from interface_usuario.outros.janela_ferramentas.catalogo_funcoes import _IMG, FUNCTIONS, Function, P, Param

# ----------------------------------------------------------------------
# DOCUMENTAÇÃO — escreve aqui o texto de cada ferramenta / comando.
# Chave = nome mostrado na lista; valor = HTML (pode ficar vazio por agora).
# ----------------------------------------------------------------------
_SHAPE_MATCHING = """
<h2>Shape matching (Shape-Based Matching)</h2>
<p>Encontra um objeto na imagem pela sua <b>forma</b> (as arestas), mesmo
rodado, com outra escala, parcialmente tapado, com ruído ou com iluminação
diferente. Segue o método de C. Steger, M. Ulrich e C. Wiedemann,
<i>Machine Vision Algorithms and Applications</i>.</p>
<p>Fica em <b>Deteção › Deteção › Pattern matching</b>.</p>

<h3>Como funciona</h3>
<ol>
<li><b>Modelo.</b> Dentro da ROI extraem-se os pontos de aresta e, em cada
um, a direção do gradiente (para onde a imagem fica mais clara). O modelo é
esse conjunto de pontos com direção. O ponto de referência (a posição
devolvida) é o centro da ROI.</li>
<li><b>Semelhança.</b> Para cada pose possível (posição, ângulo, escala) os
pontos do modelo são colocados sobre a imagem e compara-se a direção de cada
um com a direção do gradiente da imagem nesse sítio. A semelhança é a média
dos cossenos dos ângulos entre as direções: 1 = todas iguais; ~0 = nada a
ver. Como só conta a direção (não a intensidade), não depende do contraste
nem da iluminação. Pontos tapados ou sem aresta contribuem ~0, por isso uma
oclusão de 30% dá uma semelhança de ~0,7.</li>
<li><b>Procura rápida.</b> Usa uma pirâmide de imagens e um critério que
abandona cedo as poses que já não podem chegar à semelhança mínima.</li>
<li><b>Precisão.</b> A pose final é refinada com precisão subpíxel.</li>
</ol>

<h3>Criar o modelo</h3>
<ul>
<li><b>Criar modelo da imagem (ROI)</b> — desenha uma ROI à volta do objeto
numa imagem de referência e carrega no botão. A ROI deve conter o objeto e
pouco fundo.</li>
<li><b>Importar CAD (STEP/IGES)</b> + <b>vista</b> — o modelo vem dos
contornos do CAD projetados na vista escolhida (frente, topo, lado ou
isométrica). Um desenho não tem polaridade, por isso usa sempre «ignorar
polaridade local». A escala do CAD não corresponde à da imagem: define a
escala mínima/máxima para cobrir o tamanho real do objeto.</li>
</ul>

<h3>Parâmetros do modelo</h3>
<p>São os de <code>create_shape_model (Template, NumLevels, AngleStart,
AngleExtent, AngleStep, Optimization, Metric, Contrast, MinContrast,
ModelID)</code>. Os ângulos do modelo definem que rotações o modelo cobre: o
<code>find</code> só encontra rotações dentro deles. <i>Passo do ângulo</i>
(AngleStep): automático ou um valor fixo. <i>Otimização</i>: aceite como no
HALCON; o modelo usa sempre todos os pontos de aresta. O modelo não tem
escala: a escala mínima e máxima são só da procura
(<code>find_scaled_shape_model</code>), que procura o modelo a esses tamanhos.
Nos modelos de CAD o código é <code>create_shape_model_xld (Contours,
NumLevels, AngleStart, AngleExtent, AngleStep, Optimization, Metric,
MinContrast, ModelID)</code>. Na aba, os parâmetros estão em dois
separadores: <i>Modelo (create)</i> e <i>Procura (find)</i>.</p>
<p>Mudar qualquer um destes recria o modelo automaticamente.</p>
<ul>
<li><b>Métrica</b> — como trata a <i>polaridade</i> (o sentido do contraste,
ex.: objeto claro sobre fundo escuro):
  <ul>
  <li><i>Usar polaridade</i>: o contraste tem de ter o mesmo sentido do
  modelo. A mais robusta; usa-a se a iluminação não inverte.</li>
  <li><i>Ignorar polaridade global</i>: aceita também o objeto com o
  contraste todo invertido (ex.: peça escura em vez de clara).</li>
  <li><i>Ignorar polaridade local</i>: aceita inversões só em partes do
  objeto (ex.: fundo com zonas claras e escuras). A mais tolerante, mas
  também a que aceita mais falsos positivos.</li>
  </ul></li>
<li><b>Contraste (histerese)</b> — dois limiares da amplitude do gradiente
(≈ diferença de níveis de cinzento numa aresta). Uma aresta entra no modelo
se tiver pelo menos um ponto acima do valor <i>alto</i>, e continua enquanto
estiver acima do valor <i>baixo</i>. Aumenta para ignorar texturas e ruído;
diminui se faltarem arestas do objeto.</li>
<li><b>Comprimento mínimo</b> — arestas com menos píxeis do que isto são
descartadas (elimina pequenos ruídos do modelo).</li>
<li><b>Níveis da pirâmide</b> — a pirâmide são cópias da imagem com metade
da resolução em cada nível. A procura completa faz-se no nível mais pequeno
(rápido) e os candidatos são confirmados nos níveis seguintes até à resolução
original. <i>Automático</i> escolhe o maior número de níveis em que o modelo
ainda tem pontos suficientes. Mais níveis = mais rápido, mas se o objeto
ficar irreconhecível no nível de topo pode não ser encontrado; nesse caso
reduz o número.</li>
<li><b>Ângulo inicial / Extensão do ângulo</b> — gama de rotações procuradas
(ex.: −180° e 360° = qualquer rotação; −10° e 20° = só de −10° a +10°).
Quanto menor a gama, mais rápida a procura e menos falsos positivos. Extensão
0° = sem rotação.</li>
<li><b>Escala mínima / máxima</b> — gama de tamanhos procurados em relação
ao modelo (1,00 = mesmo tamanho). Iguais = sem procura de escala (mais
rápido). Os passos de ângulo e de escala são automáticos: escolhem-se para
que o ponto do modelo mais afastado da referência se mova cerca de 1 píxel.</li>
</ul>

<h3>Parâmetros da procura</h3>
<p>São os de <code>find_scaled_shape_model (Image, ModelID, AngleStart,
AngleExtent, ScaleMin, ScaleMax, MinScore, NumMatches, MaxOverlap, SubPixel,
NumLevels, Greediness, Row, Column, Angle, Scale, Score, NumFound)</code>. Têm controlos próprios na aba: mudar o
<code>find</code> não muda o <code>create</code>, e vice-versa.</p>
<p><code>NumFound</code> (opcional, a última saída) é o número de objetos
encontrados (0 = nenhum) — o mesmo que <code>|Score|</code>; serve para
decidir OK/NOK, ex.: <code>verification ('Encontrados', Image, NumFound,
'min', 1, 0, 'none', Ok_Encontrados)</code>. Sem ele (programas antigos)
continua a funcionar.</p>
<ul>
<li><b>Semelhança mínima</b> — só aceita instâncias com semelhança acima
deste valor (0–100%). Corresponde à parte visível do objeto: com 70%, o
objeto é encontrado mesmo com ~30% tapado. Baixa para aceitar mais oclusão;
sobe para evitar falsos positivos (e a procura fica mais rápida).</li>
<li><b>Nº de instâncias</b> — quantos objetos devolver no máximo (os de maior
semelhança). <i>Todas</i> = todos acima da semelhança mínima.</li>
<li><b>Sobreposição máxima</b> — quanto duas instâncias podem sobrepor-se
(0–1, medido no retângulo envolvente do modelo). Se se sobrepõem mais, fica
só a de maior semelhança. 0 = nenhuma sobreposição; 1 = permite instâncias
no mesmo sítio.</li>
<li><b>Ganância</b> (0–1) — controla o critério que abandona cedo uma pose
quando, a meio da comparação dos pontos, já não pode chegar à semelhança
mínima. <i>0</i>: critério seguro, nunca perde uma instância, mais lento.
<i>1</i>: abandona mais cedo, muito mais rápido, mas pode perder instâncias
(sobretudo se a primeira parte do modelo estiver tapada). 0,9 é um bom
compromisso.</li>
<li><b>Contraste mínimo</b> — na imagem procurada, gradientes mais fracos do
que isto são tratados como ruído (não contam). Aumenta em imagens com muito
ruído; deve ser menor do que o contraste do modelo.</li>
<li><b>Subpíxel</b> — precisão da pose final:
  <ul>
  <li><i>Nenhum</i>: posição ao píxel e ângulo ao passo de ângulo.</li>
  <li><i>Interpolação (polinómio)</i>: ajusta um polinómio de 2.º grau à
  semelhança à volta do máximo (≈ 0,1 px).</li>
  <li><i>Mínimos quadrados</i>: depois da interpolação, ajusta a pose para
  minimizar a distância entre os pontos do modelo e as arestas da imagem.
  A mais precisa (≈ 0,05–0,1 px, centésimas de grau).</li>
  </ul></li>
<li><b>Zona de inspeção</b> (imagem completa / dentro da ROI) — onde procurar: com ROI,
só se aceitam instâncias cujo ponto de referência fique dentro da ROI.</li>
</ul>

<h3>Resultado</h3>
<p>O programa mostra
<code>reduce_domain</code> + <code>create_shape_model</code> (criam o
<code>ModelID</code> a partir da imagem e da ROI indicadas),
<code>find_shape_model</code> (procura o <code>ModelID</code> na
imagem indicada) e, comentados, <code>dev_display (ModelID)</code> e
<code>dev_display_shape_matching_results</code> (janelas próprias). Os resultados são
<code>Row</code>, <code>Column</code> (posição da referência),
<code>Angle</code>, <code>Scale</code> e <code>Score</code>.</p>
<ul>
<li>Mudar a imagem ou a ROI no <code>reduce_domain</code> recria o
ModelID.</li>
<li>Mudar a imagem no <code>find_shape_model</code> muda só onde se
procura; o ModelID não muda.</li>
<li>Depois do Run, o ModelID aparece sozinho (verde, com a semelhança) na
janela «Imagem», na imagem onde foi criado.</li>
<li><code>dev_display (ModelID)</code> abre uma janela própria com o
modelo.</li>
<li>O <code>find_shape_model</code>/<code>find_scaled_shape_model</code>
mostra sozinho, a vermelho, o que encontrou na janela «Imagem» (na imagem
onde procurou).</li>
<li><code>dev_display_shape_matching_results</code> abre outra janela com
as deteções (no código gerado vem comentado).</li>
</ul>

<h3>Desenhar e usar os resultados no código</h3>
<p>Depois do Run, o código tem as variáveis da última procura (uma entrada
por instância): <code>Row</code>, <code>Column</code> (ponto de referência),
<code>Angle</code> (radianos), <code>Scale</code> e <code>Score</code> (0–1).
Ex.: <code>print(Row, Column)</code> ou
<code>if (len(Score) &gt; 0)</code>.</p>
<p><code>dev_display_shape_matching_results (ModelID, 'red', Row, Column,
Angle, ScaleR, ScaleC, Model)</code> desenha as deteções: os contornos do
modelo em cada pose encontrada, na cor indicada (<i>red, green, blue, yellow, cyan, magenta, orange,
white, black, gray</i>...). <code>ScaleR</code>/<code>ScaleC</code> são as
escalas em linhas/colunas (usa <code>1</code> ou <code>Scale</code>);
<code>Model</code> é o número do modelo (0). O desenho aparece numa janela
própria, sobre a imagem onde a procura foi feita.</p>

<h3>Dicas</h3>
<ul>
<li>Lento? Reduz a gama de ângulo/escala, sobe a semelhança mínima, sobe a
ganância ou restringe a zona com uma ROI.</li>
<li>Não encontra? Baixa a semelhança mínima, confirma a métrica (polaridade),
o contraste mínimo e a gama de ângulo/escala; experimenta menos níveis da
pirâmide.</li>
<li>Falsos positivos? Sobe a semelhança mínima ou usa «usar polaridade».</li>
</ul>
"""

_CALIPER = """
<h2>Caliper (medição 1D)</h2>
<p>Mede <b>posições de arestas, larguras e distâncias ao longo de uma linha</b>
(a <i>sonda</i>), como um paquímetro: a largura de uma peça, de uma ranhura ou
de um dente, o passo entre dentes, a distância de uma face a outra. Ao
contrário das Medições por contornos, não precisa de contornos fechados nem
de binarização: trabalha diretamente nos níveis de cinzento, e por isso é
rápido, robusto ao ruído e preciso ao subpíxel. Segue a medição 1D do HALCON
(<i>Solution Guide III-B</i>), a <i>Caliper Tool</i> do Cognex VisionPro e a
extração 1D de arestas de Steger, Ulrich e Wiedemann (<i>Machine Vision
Algorithms and Applications</i>).</p>
<h3>Como funciona</h3>
<ol>
<li><b>Perfil</b> — dentro da sonda, faz-se a <b>média dos cinzentos na
perpendicular</b> à direção de medição (largura 2×Length2, com interpolação
bilinear). Com n linhas, o ruído desce √n vezes; arestas tortas ou sujidade
pontual pesam pouco.</li>
<li><b>Derivada da Gaussiana</b> — o perfil é suavizado e derivado de uma vez
(filtro com desvio-padrão <b>Sigma</b>). Sigma maior = menos ruído mas arestas
próximas fundem-se (usar Sigma menor do que metade da distância entre
arestas).</li>
<li><b>Arestas</b> — são os extremos locais da derivada com |derivada| ≥
<b>Limiar</b> (contraste mínimo, em cinzentos por píxel). A posição
<b>subpíxel</b> é o vértice da parábola que passa pelos 3 valores em torno do
extremo; o sinal diz a <b>transição</b>: <i>positive</i> = escuro → claro no
sentido da medição, <i>negative</i> = claro → escuro.</li>
<li><b>Pares</b> — duas arestas seguidas de polaridade oposta formam um par:
<i>positive</i> mede uma zona clara (escuro→claro e depois claro→escuro),
<i>negative</i> uma zona escura. <b>IntraDistance</b> = largura de cada par,
<b>InterDistance</b> = distância entre pares seguidos.</li>
<li><b>Pontuação (difusa)</b> — com <i>Par com a largura esperada</i>
(<code>fuzzy_measure_pairs</code>), avaliam-se <b>todas</b> as combinações de
arestas e cada uma recebe uma pontuação de 0 a 1 por funções de pertença
(<code>set_fuzzy_measure</code>: largura, contraste, posição); ficam os pares
com maior pontuação, sem se sobreporem. É a ideia das funções de pontuação do
Cognex: um risco ou reflexo no meio da peça não estraga a medição da
largura.</li>
</ol>
<h3>A aba</h3>
<p>Fica em <b>Medições › Caliper</b> e, como as outras, só <b>escreve
código</b>. Cada caliper tem um nome (C1, C2...) e os resultados ficam em
variáveis com esse nome: <code>IntraDistance_C1</code>,
<code>ColumnEdge_C1</code>... (aparecem na aba Tolerâncias). Sondas:</p>
<ul>
<li><b>ROI retangular</b> — a sonda é a ROI: mede ao longo do primeiro lado
(Length1, direção Phi) e faz a média na largura (Length2). É lida no Run
(<code>get_roi_rectangle2</code>), por isso, com a <b>ROI adaptativa</b>, a
sonda acompanha a peça em posição <b>e rotação</b>; o Phi segue a rotação sem
saltar 180°, para a ordem e a polaridade das arestas ficarem presas à
peça.</li>
<li><b>ROI circular</b> — arco sobre a circunferência da ROI (dentes, furos ou
ranhuras à volta de um centro); a média é radial.</li>
<li><b>Retângulo / arco fixos</b> — valores escritos na aba.</li>
</ul>
<p>Na imagem: a sonda a verde (com a seta do sentido da medição), as arestas a
vermelho e cada par a azul com o seu <b>número</b> (1, 2, ...; as arestas
do <code>measure_pos</code> também ficam numeradas). Os valores (largura,
centro, distância ao anterior, em mm se houver calibração) ficam na lista
<b>Contornos medidos</b> da aba Geometria e na janela
<code>dev_display (ContornosMedidos)</code>, para não encher a imagem.</p>
<h3>Editar as linhas no programa</h3>
<p>As linhas do caliper editam-se como código escrito à mão; o que se
escreve fica guardado no caliper:</p>
<ul>
<li><b>Mudar o nome de uma variável de saída</b> (ex.:
<code>IntraDistance_C1</code> → <code>Largura</code>): as linhas que a usam
passam a usar o novo nome, também na Geometria e nas Tolerâncias.</li>
<li><b>Trocar uma variável de entrada por um número ou expressão</b> (ex.:
<code>Row_C1</code> → <code>250</code> no <code>gen_measure_rectangle2</code>):
só nessa linha.</li>
<li><b>Mudar um número</b> (Sigma, Limiar, valores da sonda) ou o texto
(<code>'negative'</code>, <code>'first'</code>): vai para a aba. Trocá-lo por
uma variável ou expressão (ex.: <code>MeuSigma</code>, <code>0.5 + 1</code>)
fica escrito, até se mudar esse valor na aba.</li>
<li>Uma saída não pode passar a ser um número; nesse caso a linha volta ao que
estava e a barra de estado diz porquê.</li>
</ul>
<h3>Operadores</h3>
<ul>
<li><code>gen_measure_rectangle2 (Row, Column, Phi, Length1, Length2, Width,
Height, Interpolation, MeasureHandle)</code> e <code>gen_measure_arc
(CenterRow, CenterCol, Radius, AngleStart, AngleExtent, AnnulusRadius, Width,
Height, Interpolation, MeasureHandle)</code> — criam a sonda (Width/Height =
tamanho da imagem, de <code>get_image_size</code>).</li>
<li><code>count_measure_objects (Image, MeasureHandle, Sigma, Threshold,
Transition, NumObjects)</code> — <b>deteção</b>: quantos objetos há ao longo
da sonda (ex.: os dentes de uma roda num arco), cada um um par de arestas de
polaridade oposta. Só dá o número; vem entre a sonda e a medição
(<code>measure_pos</code>, <code>measure_pairs</code> ou
<code>fuzzy_measure_pairs</code>). Na aba, todos os calipers o escrevem
sozinhos (<code>NumObjects_C1</code>, que se pode verificar nas
Tolerâncias).</li>
<li><code>measure_pos (Image, MeasureHandle, Sigma, Threshold, Transition,
Select, RowEdge, ColumnEdge, Amplitude, Distance)</code> — arestas.</li>
<li><code>measure_pairs (..., Transition, Select, RowEdgeFirst,
ColumnEdgeFirst, AmplitudeFirst, RowEdgeSecond, ColumnEdgeSecond,
AmplitudeSecond, IntraDistance, InterDistance)</code> — pares
(<i>_strongest</i>: a aresta mais forte de cada grupo).</li>
<li><code>set_fuzzy_measure</code>, <code>fuzzy_measure_pos</code>,
<code>fuzzy_measure_pairs</code> — medição pontuada.</li>
<li><code>measure_projection</code> (perfil), <code>translate_measure</code>,
<code>get_roi_rectangle2</code>, <code>get_roi_circle</code>,
<code>close_measure</code>.</li>
</ul>
<p><b>Diferenças em relação ao HALCON:</b> os ângulos estão em <b>graus</b>
(como no resto do programa). As coordenadas são de centro de píxel e as
distâncias em píxeis (× <code>MmPorPixel</code> para mm). Os resultados
são sempre <b>listas</b> (os tuplos do HALCON), mesmo com uma só aresta:
<code>IntraDistance_C1[0]</code> é a primeira largura e <code>[]</code> quer
dizer que não encontrou nada. Num <b>arco fechado</b> (AngleExtent = 360 ou
−360), <code>measure_pairs</code> e <code>count_measure_objects</code> leem o
perfil à volta: o objeto que passa pelo início do arco conta e mede-se uma
vez (no HALCON ficava cortado e perdia-se); os pares vêm pela ordem da sonda
e esse objeto fica no fim.</p>
<p><b>Na Geometria</b>: as origens «Aresta de um caliper» e «Centro de um par
de um caliper» fazem pontos a partir destes resultados (ver o tópico
Geometria).</p>
<p><b>Precisão</b> (imagens sintéticas com arestas a posições subpíxel
conhecidas, desfocadas): erro das arestas &lt; 0,04 px em qualquer ângulo da
sonda; desvio-padrão da largura com ruído σ = 8 cinzentos: 0,19 px sem média
(Length2 = 0) e 0,035 px com Length2 = 20.</p>
"""


_GEOMETRIA = """
<h2>Geometria</h2>
<p>Mede <b>cotas entre elementos</b> da peça, como num desenho técnico: a
distância entre dois furos, a distância de um furo a uma aresta, o ângulo
entre duas faces, a largura entre duas arestas paralelas... As outras abas
dão medidas de <i>um</i> contorno (área, diâmetro, comprimento de uma aresta);
a Geometria relaciona <i>vários</i>.</p>
<p>Fica em <b>Medições › Geometria</b>. Como as outras abas, só <b>escreve
código</b> na janela do programa (executado no Run e no Run contínuo); apagar
o código no programa desliga a aba, e apagar a linha de um elemento ou de uma
medição tira-o da aba. Tem três subabas:</p>
<ul>
<li><b>Contornos medidos</b> — os contornos da aba Medições, com os números usados nos elementos (ver <i>Contornos e arestas</i>).</li>
<li><b>Elementos</b> — os pontos, retas e círculos (passo 1).</li>
<li><b>Medições</b> — as cotas entre eles (passo 2).</li>
</ul>
<p>As caixas dos elementos (Ponto A, Reta B...) mostram também os pontos,
retas e círculos criados por <b>código escrito à mão</b> no programa, marcados
<i>(do programa)</i>. São reconhecidos pelas saídas dos operadores de
geometria (ex.: <code>get_contour_edge (1, 2, RowB_L2, ColB_L2, RowE_L2,
ColE_L2)</code> dá a reta L2; <code>intersection_lines (..., RowI, ColI,
Par)</code> o ponto RowI/ColI) e pelas atribuições com os nomes da aba
(<code>Row_P2 := 100</code> e <code>Col_P2 := 200</code> dão o ponto P2;
RowB_/ColB_/RowE_/ColE_ uma reta; Row_/Col_/Radius_ um círculo). Basta
escolhê-los numa medição: a aba escreve, por exemplo,
<code>distance_pp (Row_P1, Col_P1, Row_P2, Col_P2, Distancia1)</code>.</p>
<p>O número entre parênteses no título de cada subaba é quantos itens tem (ex.: <i>Elementos (6)</i>). O estado (o que falta completar) fica sempre à vista por baixo das subabas.</p>

<h3>1. Elementos</h3>
<p>Na subaba <b>Elementos</b>, escolhe o tipo (<b>Ponto</b>, <b>Reta</b> ou <b>Círculo</b>), carrega em
<b>Adicionar</b> e escolhe a <b>origem</b>:</p>
<table border="1" cellspacing="0" cellpadding="4">
<tr><th>Elemento</th><th>Origem</th></tr>
<tr><td rowspan="10">Ponto</td><td>Centro de um contorno medido (contorno N)</td></tr>
<tr><td>Centroide (aba Centroide)</td></tr>
<tr><td>Deteção do shape matching (n.º da deteção)</td></tr>
<tr><td>Centro de um blob (n.º do blob)</td></tr>
<tr><td>Coordenadas fixas (Row, Column)</td></tr>
<tr><td>Aresta de um caliper (caliper, aresta N pela ordem da sonda)</td></tr>
<tr><td>Centro de um par de um caliper (caliper, par N)</td></tr>
<tr><td>Ponto médio de dois pontos</td></tr>
<tr><td>Interseção de duas retas (ex.: um canto)</td></tr>
<tr><td>Projeção de um ponto numa reta</td></tr>
<tr><td rowspan="4">Reta</td><td>Aresta de um contorno medido (contorno N, aresta K)</td></tr>
<tr><td>Reta por dois pontos</td></tr>
<tr><td>Reta ajustada a três pontos (mínimos quadrados; ex.: três calipers numa face)</td></tr>
<tr><td>Reta ajustada aos centros dos blobs</td></tr>
<tr><td rowspan="3">Círculo</td><td>Círculo ajustado a um contorno medido (ex.: um furo)</td></tr>
<tr><td>Círculo por três pontos</td></tr>
<tr><td>Círculo ajustado aos centros dos blobs (ex.: furos numa flange)</td></tr>
</table>
<p>Onde se pede um ponto pode usar-se um círculo: conta o centro. Um elemento
só pode usar elementos definidos <b>antes</b> dele na lista.</p>
<p><b>Pontos de um caliper</b> (aba Medições › Caliper): a aba escreve as
mesmas linhas que se escreveriam à mão com as variáveis do caliper, que são
listas (índice 0 = primeiro). Ex.: aresta 2 de um caliper de arestas →
<code>Row_P1 := RowEdge_C2[1]</code>; num caliper de pares, as arestas contam
pela ordem da sonda (1 e 2 = 1.ª e 2.ª do par 1, 3 e 4 = do par 2...) →
<code>Row_P1 := RowFirst_C1[1]</code>; centro do par 2 →
<code>Row_P1 := (RowFirst_C1[1] + RowSecond_C1[1]) / 2</code>. Para medir uma
face reta com precisão, põe <b>três calipers</b> atravessados à face e usa
«Reta ajustada a três pontos» (<code>fit_line_points ([Row_P1, Row_P2,
Row_P3], [Col_P1, Col_P2, Col_P3], ...)</code>). Se o caliper encontrar menos
arestas do que o número pedido, o Run diz qual a lista e quantos elementos
tem.</p>

<h3>Contornos e arestas</h3>
<p>Os contornos vêm da aba Medições: ativa a <b>deteção de contornos</b> e
também o <b>Ajuste</b> ou a <b>Medição</b>, e carrega em <b>Run</b>. A subaba
<b>Contornos medidos</b> lista cada contorno com o centro, se é um círculo, o
número de arestas e quais são as <b>arestas longas</b>, os valores medidos
por mínimos quadrados (diâmetro, arestas, área, perímetro) e os resultados de
cada caliper (pares e arestas, com os números da imagem). Na imagem as
medições só mostram o <b>número</b> do contorno. No programa,
<code>dev_display (ContornosMedidos)</code> abre esta lista numa janela, que se
atualiza a cada Run. Os valores ficam em variáveis com o número do contorno:
<code>Area1</code>, <code>Perimeter1</code>, <code>Diameter3</code> (só nos
contornos com diâmetro), <code>Radius3</code> (raio do círculo; num contorno
com arcos, como um rasgo, a lista dos raios dos arcos R1, R2...) e <code>EdgeLengths1</code> (lista das arestas do
contorno 1: <code>EdgeLengths1[0]</code> é a aresta A1);
<code>NumContours</code> diz quantos há e
<code>contour_values ('Area')</code> junta os de todos numa lista (ex.:
<code>any (contour_values ('Area') &gt; 5000)</code>).
<code>dev_display_contornos (1)</code> mostra na imagem só o contorno 1, com
as arestas <i>A1</i>, <i>A2</i>..., os arcos <i>Arc1</i>, <i>Arc2</i>... e
o diâmetro (Ø) identificados (os valores ficam na lista); várias linhas
mostram vários contornos e cada Run volta a mostrar todos. A imagem mostra o
número de cada contorno e das arestas longas (<i>a1</i>, <i>a3</i>...) com a
aba Geometria aberta e também quando o programa tem código de contornos
escrito à mão (<code>get_contour_edge</code>, <code>get_contour_circle</code>...).
É só uma ajuda para escolher os números: não escreve nem executa nada.</p>
<ul>
<li><b>Deteção</b> (só o que está em cada artigo): o <b>Canny-Steger</b>
(Cheng et al., 2025: fecho + bilateral, Canny com Th2 = Otsu e Th1 = Th2/2,
Steger com os operadores da figura 8 e ponto aceite só se
(t·ex, t·ey) ∈ [−½, ½]²) e o <b>Roberts-Zernike</b> (Xie et al., 2020:
Roberts melhorado com R &gt; τ_R, momentos de Zernike 7×7, τ de k por Otsu,
ponto se k ≥ τ e l ≤ δ, posição pela eq. 20) dão pontos subpíxel soltos,
com a normal à aresta em cada um. τ_R é escolhido pelo utilizador, como no
artigo (60 por omissão).</li>
<li><b>Ligação em contornos</b> (1.º passo do ajuste; livro de Steger 3.7.3 e
<code>union_adjacent_contours_xld</code> do HALCON): os pontos são ligados
ao longo de cada aresta (o seguinte é o vizinho com menor distância +
mudança de direção); as falhas onde o detetor não deu ponto (até 12 px, na
direção da aresta) são unidas. Cada aresta dá <b>um só contorno</b>.</li>
<li><b>Mínimos quadrados</b> (só o ajuste e os cálculos; como o <code>segment_contours_xld</code> +
<code>fit_line_contour_xld</code> / <code>fit_circle_contour_xld</code> do
HALCON; Steger, Ulrich e Wiedemann, <i>Machine Vision Algorithms and
Applications</i>, 3.8): o contorno é dividido em <b>retas e arcos</b> (desvio
máximo de 1 px), cada troço é ajustado de forma robusta (σ pela mediana,
1.ª iteração com pesos de Huber e as seguintes com os de Tukey, sem 3 pontos
em cada ponta; circunferências pela distância geométrica) e os cantos são as <b>interseções</b> das primitivas vizinhas (o
ponto de tangência quando uma reta encosta a um arco). Um troço é reta se
nenhum dos seus pontos se afastar mais de 2 px da corda entre as pontas
(critério de Ramer); senão é arco. Um <b>canto arredondado</b> entre dois
lados (retas de 40 px ou mais) que a divisão deixou em «arco + reta curta»
ou em retas curtas passa a <b>um só arco</b>, ajustado aos pontos do canto
todo — com as pontas dos lados onde os pontos já saem da reta (mais de 2σ,
o mesmo limite do ajuste robusto) — se ficar mais perto deles do que os
troços que substitui, ou se explicar melhor os pontos pelo AIC geométrico
de Kanatani (soma dos quadrados das distâncias + 2·σ² por parâmetro: o
arco tem 3, cada reta 2). Assim um canto curto, com menos de 2 px de
flecha, também fica arco; fica reta só se os pontos do canto forem mesmo
retos ou muito ruidosos. Entre duas retas, o arco do canto é o livre ou
o <b>tangente aos dois lados</b> (centro na bissetriz, só o raio ajustado),
o de menor AIC; o livre só fica se cortar as duas retas — senão o contorno
teria um degrau entre a reta e o arco. Um arco muito longo e quase reto
(flecha abaixo de 2 px) conta como lado. Uma
<b>falha</b> no contorno (pontos seguidos a mais de 3 px, ex.: um canto
sem aresta) não entra em nenhuma reta nem arco: as primitivas dos dois
lados cortam-se nela. As <b>arestas</b> são
só os troços retos, numerados pela ordem do contorno; os arcos aparecem à
parte (raio, ângulo, comprimento) e um furo redondo tem 0 arestas. A área e
o perímetro são os da figura formada pelas retas e pelos arcos. Um contorno
aberto que dá <b>mais de uma volta</b> (ex.: furo com a parede à vista: duas
arestas paralelas ligadas em espiral) é ajustado como figura fechada: a 1.ª
volta e a última são ajustadas e fica a de menor erro quadrático médio.</li>
<li><b>Ajuste de segmentos de reta</b> (opção da página «Medição»; como o
<code>union_collinear_contours_xld</code> do HALCON): um lado partido em duas
retas por um degrau pequeno na aresta (ex.: 1–2 px) passa a <b>uma só
reta</b>, ajustada aos pontos das duas. Juntam-se duas retas seguidas se o
ângulo entre elas for ≤ <i>AnguloMax</i> (graus), se as pontas de cada uma
estiverem a ≤ <i>DesvioMax</i> px da outra e se a falha entre elas for ≤
<i>FalhaMaxAbs</i> px e ≤ <i>FalhaMaxRel</i> × a mais longa. Os arcos e as
outras retas não mudam; os cantos voltam a ser as interseções.
<code>fit_least_squares (Contour, Polygon)</code> →
<code>union_collinear_contours_xld (Polygon, UnionPolygon, 10, 1, 2, 5, 'attr_keep')</code> →
<code>measure_polygon (UnionPolygon, ...)</code>.</li>
<li>Se, mesmo assim, duas arestas muito próximas derem contornos quase
iguais, a lista marca o segundo como <i>«repete o contorno N»</i>: usa
qualquer um dos dois.</li>
<li>Os números seguem a ordem da deteção: se a peça ou a iluminação mudarem
muito, confirma que o contorno N continua a ser o mesmo.</li>
</ul>

<h3>2. Medições</h3>
<p>Na subaba <b>Medições</b>, <b>Adicionar medição</b>, escolhe a medição e os elementos. O resultado fica
na variável com o nome da medição (ex.: <code>Distancia1</code>, que podes
mudar para <code>DistFuros</code>).</p>
<ul>
<li><b>Distância entre dois pontos</b> (ou centros de círculos).</li>
<li><b>Distância de um ponto a uma reta</b> — perpendicular à reta infinita.</li>
<li><b>Distância de um ponto a um segmento</b> — à extremidade, se a
perpendicular cair fora do segmento.</li>
<li><b>Distância entre duas retas (paralelas)</b> — do meio da reta B à reta A
(ex.: largura de uma peça).</li>
<li><b>Ângulo entre duas retas</b> — de 0 a 180°, entre as direções das
arestas (do 1.º ao 2.º ponto de cada uma). Arestas paralelas dão 0° ou
180°; o ângulo sem sentido (0–90°) é <code>min(A, 180 - A)</code>.</li>
<li><b>Ângulo de uma reta com a horizontal</b> — −180° a 180°, sentido
anti-horário (como se vê no ecrã).</li>
<li><b>Diâmetro de um círculo</b>.</li>
</ul>

<h3>Unidades</h3>
<ul>
<li>Distâncias e diâmetros: <b>mm</b> se houver calibração (aba Calibração),
senão píxeis.</li>
<li>Ângulos: <b>graus</b>.</li>
<li>Coordenadas (Row, Column) e raios dos elementos: sempre em píxeis — são
posições na imagem.</li>
</ul>

<h3>Verificar com tolerâncias</h3>
<p>As medições aparecem na lista de variáveis da aba <b>Tolerâncias</b>:
por exemplo <code>DistFuros</code> com nominal 25 e ±0,05 mm. Assim a peça
fica OK/NOK pelas cotas do desenho e o resultado pode seguir para o PLC.</p>

<h3>Código</h3>
<p>A aba escreve o código no fim do programa, antes das tolerâncias. Exemplo
(dois furos e uma aresta):</p>
<pre>get_contour_circle (3, Row_Furo1, Col_Furo1, Radius_Furo1)
get_contour_circle (4, Row_Furo2, Col_Furo2, Radius_Furo2)
get_contour_edge (1, 3, RowB_Base, ColB_Base, RowE_Base, ColE_Base)
distance_pp (Row_Furo1, Col_Furo1, Row_Furo2, Col_Furo2, DistFuros)
distance_pl (Row_Furo1, Col_Furo1, RowB_Base, ColB_Base, RowE_Base, ColE_Base, DistBase)
circle_diameter (Row_Furo1, Col_Furo1, Radius_Furo1, DiamFuro1)</pre>
<p>Variáveis de cada elemento: ponto <code>Row_X, Col_X</code>; reta
<code>RowB_X, ColB_X, RowE_X, ColE_X</code> (início e fim); círculo
<code>Row_X, Col_X, Radius_X</code>. Mudar no programa o número do contorno,
da aresta, da deteção/blob ou as coordenadas fixas atualiza a aba.</p>
<p>Os mesmos operadores podem ser escritos à mão (Procurar › categoria
<b>Geometria</b>):</p>
<ul>
<li><code>distance_pp (Row1, Column1, Row2, Column2, Distance)</code></li>
<li><code>distance_pl / distance_ps (Row, Column, Row1, Column1, Row2, Column2, Distance)</code></li>
<li><code>angle_ll (RowA1, ColumnA1, RowA2, ColumnA2, RowB1, ColumnB1, RowB2, ColumnB2, Angle)</code></li>
<li><code>angle_lx (Row1, Column1, Row2, Column2, Angle)</code></li>
<li><code>intersection_lines (…retas A e B…, Row, Column, IsParallel)</code></li>
<li><code>projection_pl</code>, <code>midpoint_pp</code>, <code>circle_3points</code>,
<code>circle_diameter</code></li>
<li><code>fit_line_points / fit_circle_points (Rows, Columns, …)</code> — ajustados
a listas de pontos</li>
<li><code>get_contour_center / get_contour_circle / count_contour_edges /
get_contour_edge</code> — contornos da aba Medições (o <code>get_contour_circle</code>
só num contorno redondo; noutro dá erro)</li>
</ul>
<p>Com listas (ex.: várias deteções do shape matching) a operação é feita
elemento a elemento.</p>

<h3>Na imagem</h3>
<p>Depois do Run: as cotas com o valor (azul), as retas usadas (prolongadas
quando a medida é à reta infinita), o arco do ângulo e os pontos/círculos
construídos (amarelo).</p>
"""

_TOLERANCIAS = """
<h2>Tolerâncias (OK/NOK)</h2>
<p>Decide se a peça está <b>dentro das medidas</b>. Cada verificação compara
um valor medido com o <b>valor nominal</b> (o valor do desenho) e a
<b>tolerância</b> (a margem aceite):</p>
<ul>
<li><b>OK</b> — o valor está dentro dos limites: a medida está boa.</li>
<li><b>NOK</b> (não OK) — o valor está fora: a peça é rejeitada.</li>
</ul>
<p>A peça só é OK se <b>todas</b> as verificações forem OK. O resultado fica
na variável <code>PecaOk</code> (1 = OK, 0 = NOK), pronta para enviar ao PLC.</p>
<p>Fica em <b>Verificação › Tolerâncias</b>. Como as outras abas, a aba
<b>só escreve código</b> na janela do programa: ativá-la escreve o código,
que é executado no <b>Run</b> e no <b>Run contínuo</b>. Apagar o código no
programa desliga a aba (apagar só uma linha tira esse item da aba).</p>

<h3>Exemplo</h3>
<p>Um furo com diâmetro de <b>10 mm ± 0,1 mm</b>: os limites são 9,9 e
10,1 mm.</p>
<table border="1" cellspacing="0" cellpadding="4">
<tr><th>Diâmetro medido</th><th>Resultado</th></tr>
<tr><td>10,04 mm</td><td><b style="color:#2e9e3e">OK</b></td></tr>
<tr><td>9,85 mm</td><td><b style="color:#d63030">NOK</b> (furo pequeno demais)</td></tr>
<tr><td>9,90 mm</td><td><b style="color:#2e9e3e">OK</b> (os limites contam como dentro)</td></tr>
</table>

<h3>Usar a aba</h3>
<p>A aba tem duas subabas: <b>Verificações</b> (a tabela) e <b>Imagens NOK</b>. O título indica quantas verificações há e se as imagens estão ativas (ex.: <i>Imagens NOK (ativo)</i>). Por baixo das subabas fica o estado do código (o que falta completar). O envio ao PLC escreve-se à mão (ver <i>Enviar ao PLC</i>).</p>
<ol>
<li>Marca <b>Ativar verificação de tolerâncias</b>.</li>
<li>Na subaba <b>Verificações</b>, <b>Adicionar verificação</b> e preenche a linha (duplo clique na célula):
  <ul>
  <li><i>Nome</i> — aparece no resultado (ex.: Diametro furo).</li>
  <li><i>Variável</i> — o valor medido: escolhe da lista (Diameter1, Area1,
  Perimeter1, EdgeLengths1, BlobArea, Row, Score...; o número é o do
  contorno) ou escreve uma variável ou expressão do programa (ex.:
  <code>EdgeLengths1[0]</code>).</li>
  <li><i>Critério</i> — <b>Tolerância</b> (nominal ± desvios, para medidas),
  <b>Mínimo (≥)</b> ou <b>Máximo (≤)</b> (um só limiar, para scores da
  deteção). Ver <i>Critério</i>, abaixo.</li>
  <li><i>Imagem</i> — a imagem (câmara) da verificação, escrita como
  argumento no código; com uma só imagem é essa (ver <i>Várias câmaras</i>,
  abaixo).</li>
  <li><i>Nominal / Limiar</i>, <i>Tol −</i>, <i>Tol +</i> e <i>Unidade</i>
  (escolhe da lista: mm, µm, px, mm², °, %, σ, ... ou <i>(sem unidade)</i>,
  ex.: para o Score; ao escolher a variável a aba sugere uma). Com Mínimo
  só conta Tol − (limite = limiar + Tol −) e Tol + fica a cinzento (—); com
  Máximo só conta Tol +.</li>
  </ul></li>
<li>Carrega em <b>Run</b>. O resultado vê-se na imagem (selo OK/NOK), na
janela de variáveis (<i>Inspecao</i>, <code>PecaOk</code>,
<code>Ok_...</code>) e na janela <b>Tolerâncias</b> (botão <b>Abrir em
janela</b>, ver <i>Resultado</i>).</li>
</ol>
<p>A tolerância escreve-se sempre como <b>nominal e desvios</b>: Tol − e
Tol + são desvios ao nominal, <b>com sinal</b>. 10 ± 0,1 escreve-se
Tol − = -0,1 e Tol + = 0,1. Uma tolerância só para cima (ex.: um furo 10 H7,
0/+0,015) escreve-se Tol − = 0 e Tol + = 0,015.</p>
<p>Se a variável tiver vários valores (ex.: um diâmetro por contorno), a
verificação só é OK se <b>todos</b> estiverem dentro. Sem medição (lista
vazia) é NOK.</p>

<h3>Critério: tolerância, mínimo ou máximo</h3>
<table border="1" cellspacing="0" cellpadding="4">
<tr><th>Critério</th><th>A peça é OK se</th><th>Para</th><th>No código</th></tr>
<tr><td>Tolerância</td><td>Nominal + Tol − ≤ valor ≤ Nominal + Tol +</td>
<td>medidas (diâmetro, área, ...)</td><td><code>'tol', 10, -0.1, 0.1</code></td></tr>
<tr><td>Mínimo (≥)</td><td>valor ≥ limiar + Tol −</td>
<td>confiança: <code>MaxScore</code>, <code>Score</code></td><td><code>'min', 80, 0, 'none'</code></td></tr>
<tr><td>Máximo (≤)</td><td>valor ≤ limiar + Tol +</td>
<td>anomalia: <code>AnomalyScore</code>; nº de defeitos: <code>AnomalyMap</code></td>
<td><code>'max', 3, 'none', 0</code></td></tr>
</table>
<p>No código, o critério é o 4.º argumento do <code>verification</code>
(<code>'tol'</code>, <code>'min'</code> ou <code>'max'</code>), com o limiar
no lugar do nominal. Com <code>'min'</code> só conta TolInf (o limite é
Limiar + TolInf; <code>'none'</code> = 0) e com <code>'max'</code> só TolSup;
podem mudar-se à mão no programa. O último argumento (<code>Ok_...</code>)
também se muda à mão, e não muda quando se muda o nome da verificação. Mudar o
critério à mão no programa muda a coluna <i>Critério</i> da tabela. Os
programas antigos, sem o critério, continuam a funcionar (o critério deduz-se
das tolerâncias: <code>80, 0, 'none'</code> é um Mínimo).</p>
<p>Ao escolher a variável, a aba sugere o critério e um limiar de partida:
<code>AnomalyScore</code> → Máximo 3 σ, <code>AnomalyMap</code> → Máximo 0,
<code>MaxScore</code> → Mínimo 80 %, <code>Score</code> (shape matching) →
Mínimo 0,7. Um critério escolhido à mão não muda ao trocar a variável. O
limiar de partida é só um ponto de partida: afina-o com peças OK e NOK
reais.</p>

<h3>Verificar a deteção de defeitos</h3>
<p>As inspeções da aba Deteção devolvem, além da contagem, um <b>score</b>
(4.º argumento, opcional) que se verifica nesta tabela como qualquer medida:</p>
<pre>anomaly_patchcore (Image, 1, AnomalyMap, AnomalyScore)
detect_objects_yolo (Image, 25, Detections, MaxScore)
verification ('Anomalia', Image, AnomalyScore, 'max', 3, 'none', 0, Ok_Anomalia)
verification ('Confianca', Image, MaxScore, 'min', 80, 0, 'none', Ok_Confianca)
verification ('Diametro', Image, Diameter, 'tol', 10, -0.1, 0.1, Ok_Diametro)</pre>
<ul>
<li><code>AnomalyScore</code> (PatchCore, FastFlow) — o maior desvio ao normal
dentro da ROI, em <b>desvios-padrão (σ)</b> face às imagens do treino. Maior =
pior: verifica-se com <b>Máximo</b>. Não depende da Sensibilidade (essa só
decide que regiões se desenham e contam em <code>AnomalyMap</code>).</li>
<li><code>MaxScore</code> (YOLO) — a melhor confiança, em %, das deteções
acima do <code>MinScore</code>; <b>0 sem deteções</b> (logo NOK com Mínimo).
Maior = melhor: verifica-se com <b>Mínimo</b>.</li>
<li>Assim a peça só é OK se as medidas <b>e</b> a deteção estiverem bem:
<code>PecaOk</code> junta todas as verificações.</li>
</ul>

<h3>Código</h3>
<p>A aba escreve uma linha por verificação, no fim do programa:</p>
<pre>verification ('Diametro furo', Image, Diameter, 'tol', 10, -0.1, 0.1, Ok_Diametro_furo)</pre>
<p><code>verification (Nome, Image, Valor, Criterio, Nominal, TolInf, TolSup, Ok [, Desvio])</code></p>
<ul>
<li><code>Image</code>: a imagem da verificação (Image, Image2, ...);
<code>'none'</code> quando não interessa (ex.: verificar o valor de uma
variável).</li>
<li><code>Criterio</code>: <code>'tol'</code> (tolerância),
<code>'min'</code> (Valor &gt;= Nominal) ou <code>'max'</code>
(Valor &lt;= Nominal). Sem ele (programas antigos) é <code>'tol'</code>.</li>
<li>Limites com <code>'tol'</code>: <code>Nominal + TolInf &lt;= Valor &lt;= Nominal + TolSup</code>.
<code>'none'</code> numa tolerância = sem limite desse lado (ex.:
<code>verification ('Max', 'none', N, 'tol', 5, 'none', 1, Ok)</code> só exige
N &lt;= 6).</li>
<li>Na tabela da aba escreve-se <code>none</code> nas colunas Imagem, Tol − e
Tol + que não se usam.</li>
<li><code>Ok</code> = 1 dentro, 0 fora. <code>Desvio</code> (opcional) =
Valor − Nominal (o pior, numa lista).</li>
<li><code>PecaOk</code> = 1 se todas as verificações do ciclo forem OK.</li>
</ul>
<p>Alterar os números ou o nome nesta linha do programa atualiza a tabela.
Também se pode escrever à mão (ou pelo <i>Procurar</i>, categoria
<b>Inspeção</b>), por exemplo para decidir com <code>if</code>:</p>
<pre>verification ('Diametro', Image, Diameter3, 'tol', 10.0, -0.1, 0.1, OkD)
verification ('Area', Image, Area1, 'tol', 450, -15, 15, OkA)
if (PecaOk)
    print ('Peça boa')
else
    print ('Peça rejeitada')
endif</pre>

<h3>Ciclos e câmara</h3>
<p>As verificações recomeçam em cada Run e em cada imagem nova
(<code>grab_image</code> / <code>read_image</code>): num ciclo, o
<code>PecaOk</code> é o da peça atual. Se a mesma verificação aparecer duas
vezes no mesmo ciclo, conta a última.</p>

<h3>Resultado</h3>
<ul>
<li>Na imagem: selo <b style="color:#2e9e3e">OK</b> verde ou
<b style="color:#d63030">NOK</b> vermelho, com as verificações que falharam
(valor medido e limites: <code>[9.9; 10.1]</code> numa tolerância,
<code>(≤ 3)</code> ou <code>(≥ 80)</code> num limiar).</li>
<li>Nas variáveis: a variável <b>Inspecao</b> (verde/vermelha) com
<code>PecaOk</code>, o número de verificações, quantas falharam e uma linha por
verificação.</li>
<li>Contadores (opção <b>Contar peças</b>, ligada por omissão): a aba escreve
<code>count_parts (PecaOk, NumPecas, NumOk, NumNok)</code>. Os totais
<b>somam ao longo do Run contínuo</b> e recomeçam em cada Run. A contagem
(peças, OK, NOK e % OK; e cada câmara) aparece na aba, por baixo das
subabas, na janela <b>Tolerâncias</b> e na janela de variáveis. Um
<code>count_parts</code> escrito à mão também conta.</li>
<li>Janela <b>Tolerâncias</b> (botão <b>Abrir em janela</b>, na aba): a peça
OK/NOK, o resultado de cada câmara, uma linha por verificação (nome, grupo,
medido, critério — <code>10 (-0.1 / +0.1)</code>, <code>≥ 80</code> ou
<code>≤ 3</code> —, desvio e estado) e a contagem. Num limiar, o desvio é a
margem até ao limiar (ex.: 4,2 com ≤ 3 dá 1,2). Mostra
<b>todas</b> as verificações do último Run, também os
<code>verification</code> escritos à mão — útil quando se programa sem a
aba. Atualiza-se em cada Run e no Run contínuo; só mostra, não muda o
programa.</li>
<li>No programa, <code>dev_display (Verificacao)</code> abre esta janela ao
dar Run (o bloco das tolerâncias já traz a linha comentada: basta tirar o
<code>*</code>). Se for fechada, o Run seguinte volta a abri-la; no Run
contínuo atualiza-se sem roubar o foco.</li>
<li><code>dev_display_update (Verificacao)</code> faz o mesmo mas
<b>acumula</b>: as verificações feitas até essa linha juntam-se às das vezes
anteriores (coluna «Ciclo»). Num ciclo <code>for</code>/<code>while</code>
põe-se no fim de cada volta, depois das verificações; a janela mostra todas
as voltas, quantas deram OK e NOK. Recomeça em cada Run (no Run contínuo
continua a somar, como a contagem).</li>
</ul>

<h3>Enviar ao PLC</h3>
<p>A aba não envia nada: o envio escreve-se <b>à mão</b> no programa, depois
das verificações (onde quiseres, ex.: dentro de um <code>if</code>), com
<code>PecaOk</code> e as outras variáveis. Por TCP/IP:</p>
<pre>open_socket_connect ('192.168.0.10', 5000, Socket)
send_data (Socket, 'Y=' + int(PecaOk))</pre>
<p><code>'Y=' + int(PecaOk)</code> envia <code>Y=1</code> (peça boa) ou
<code>Y=0</code> (rejeitar); pode levar também medidas, ex.:
<code>'Y=' + int(PecaOk) + ';D=' + Diameter1</code>. Por OPC UA:</p>
<pre>open_opc_ua_server ('opc.tcp://192.168.0.10:4840', OpcUa)
connect_opc_ua_server (OpcUa)
set_opc_ua_value (OpcUa, 'ns=2;s=Resultado', PecaOk)</pre>
<p>No Run contínuo a ligação aberta fica aberta entre ciclos. O formato da
mensagem é o que o programa do PLC espera. Os comandos estão no catálogo
<i>Procurar</i> (categoria Comunicação).</p>

<h3>Exportar para JSON (ex.: CNC)</h3>
<p>Escolhem-se as variáveis a enviar e grava-se o ficheiro que o outro
equipamento lê:</p>
<pre>select_variables (CentroidRow, CentroidColumn, Dados)
write_json (Dados, 'C:/cnc', 'centroides')</pre>
<p>O ficheiro fica <code>{"CentroidRow": ..., "CentroidColumn": ...}</code>
(listas incluídas, se houver várias peças). O último argumento do
<code>select_variables</code> é a variável de saída. O <code>write_json</code>
grava <code>centroides.json</code> dentro da pasta <code>C:/cnc</code> (a pasta
e o nome podem ser variáveis, ex.: <code>Pasta := 'C:/cnc'</code>) e substitui o ficheiro em cada Run (no Run contínuo, em cada ciclo), sem o
deixar escrito a meio.</p>

<h3>Várias câmaras</h3>
<p>Com várias fontes (câmaras ligadas e/ou imagens abertas: Image1, Image2,
...) cada verificação fica ligada a uma imagem (coluna <b>Imagem</b>); ao
adicionar, a aba sugere a imagem da ferramenta que mede a variável (as
medições e a geometria usam a imagem das Medições). Escolhe <i>—</i> para
uma verificação que não é de nenhuma câmara em particular (no código,
<code>''</code>).</p>
<p>A imagem é o segundo argumento de cada <code>verification</code>:</p>
<pre>verification ('Geral', '', DistFuros, 'tol', 180, -2, 2, Ok_Geral)
verification ('Furo cam1', Image1, Diameter, 'tol', 10, -0.1, 0.1, Ok_Furo_cam1)
verification ('Largura cam2', Image2, Largura1, 'tol', 91, -1, 1, Ok_Largura_cam2)</pre>
<ul>
<li><code>PecaOk_Image1</code>, <code>PecaOk_Image2</code>, ... — resultado
de <b>cada câmara</b> (só as verificações dessa fonte).</li>
<li><code>PecaOk</code> — resultado <b>global</b> da peça: todas as
verificações de todas as câmaras OK.</li>
<li>Programas antigos com <code>check_tolerance</code> e
<code>set_check_group</code> continuam a funcionar.</li>
</ul>
<p>Com os contadores ligados há também um <code>count_parts</code> por câmara
(<code>NumPecas_Image2</code>, <code>NumNok_Image2</code>...). O selo na imagem é o da câmara
mostrada, com o resultado global na última linha
(<i>Peça (todas): NOK</i>). Cada fonte guarda o seu número enquanto está aberta:
ao remover uma, as outras não mudam (a Image3 continua Image3) e o código
escrito também não muda; uma variável que deixe de existir dá erro no Run.</p>
<p>Para enviar ao PLC o resultado de cada câmara, junta-os na mensagem do
<code>send_data</code> escrito à mão, ex.:
<code>send_data (Socket, 'C1=' + int(PecaOk_Image1) + ';C2=' + int(PecaOk_Image2) + ';P=' + int(PecaOk))</code>
envia <code>C1=1;C2=0;P=0</code>. Em OPC UA, uma linha
<code>set_opc_ua_value</code> por câmara.</p>
<p>Com uma só fonte não há coluna nem grupos: o programa fica como antes.</p>

<h3>Câmaras industriais (GenICam)</h3>
<p>Câmaras GigE Vision / USB3 Vision ligam-se pelo GenTL (biblioteca
<i>harvesters</i>). Em <b>Editar ▸ Câmara ▸ Câmaras industriais (GenICam)…</b>:</p>
<ul>
  <li>acrescenta o produtor GenTL (<code>.cti</code>) do fabricante da câmara
  (ou «Do sistema», que lê <code>GENICAM_GENTL64_PATH</code>). Sem câmara,
  «Simulador» acrescenta o <code>viky.cti</code> que vem com o pacote
  genicam: três câmaras virtuais (um quadrado vermelho, verde ou azul a
  mexer-se, 400×400, ~20 img/s), sem exposição, ganho nem trigger;</li>
  <li>«Procurar câmaras» e escolhe a câmara de cada lugar. A <b>câmara 1 está
  sempre reservada à webcam / câmaras USB</b>: as câmaras industriais só
  podem ficar na <b>2, 3 ou 4</b>;</li>
  <li>em «Parâmetros», os valores assinalados (exposição, ganho, ritmo,
  formato, ROI, trigger) são escritos sempre que a câmara liga; com ela
  ligada, «Aplicar» escreve-os logo.</li>
</ul>
<p>As câmaras escolhidas e os parâmetros valem até fechar o programa: ao
abri-lo outra vez escolhem-se de novo (só a lista dos <code>.cti</code>
fica guardada). Para os ter já prontos, usa «Guardar configuração» /
«Importar configuração».</p>
<p>Depois assinala o lugar em «Câmaras a ligar» e «Ligar câmara»: no programa
continua a ser <code>grab_image (Image2, AcqHandle2)</code>. Os parâmetros
também se mudam no código, na linha em que o Run lá chega:</p>
<pre>set_framegrabber_param (AcqHandle2, 'ExposureTime', 5000)
get_framegrabber_param (AcqHandle2, 'Gain', Ganho)</pre>
<p>As imagens chegam sempre a cores (BGR), mesmo nas câmaras Mono, para
funcionarem com todas as ferramentas.</p>
<p><b>Trigger da câmara.</b> Em <b>Aquisição</b> ▸ modo trigger, escolhe o
sensor «Trigger da câmara GenICam» e a entrada onde o sensor está ligado à
câmara (<code>Line0</code>…) e o flanco. No Run contínuo a câmara mostrada
(2, 3 ou 4) passa a <code>TriggerMode = On</code>: só tira a imagem quando
recebe o sinal, e cada imagem é uma peça (um ciclo do programa). O atraso é
o <code>TriggerDelay</code> da câmara. Ao parar, a câmara volta ao live.
Com a entrada «Software», os botões 0/1 do painel IoT fazem de sensor e
enviam um <code>TriggerSoftware</code> à câmara (para testar sem fios).
Imagens que chegam com o ciclo anterior ainda a correr contam como disparos
perdidos.</p>
<p>Num <code>while (true)</code> com <code>grab_image</code>, uma câmara em
modo trigger espera pelo disparo o tempo que for preciso (o Stop continua a
funcionar).</p>

<h3>Imagens NOK</h3>
<p>Na subaba <b>Imagens NOK</b>, com a aba ativa (<b>Ativar</b>), <b>Guardar a imagem de cada peça NOK</b> e
uma pasta escolhida, a aba escreve no programa o código que grava a imagem
original (sem desenhos) de cada peça NOK, com a data e a hora no nome:</p>
<pre>get_system_time (MSecond, Second, Minute, Hour, Day, YDay, Month, Year)
if (PecaOk == 0)
    write_image (Image, 'png', 0, 'C:/nok/NOK_' + Year + '-' + Month + '-' + Day + '_' + Hour + '-' + Minute + '-' + Second + '-' + MSecond)
endif</pre>
<p>Dá, por exemplo, <code>NOK_2026-11-9_14-30-12-517.png</code>. A pasta é
criada se não existir. Para mudar a pasta, muda-a na aba ou no texto do
<code>write_image</code> no programa. Com várias câmaras há um
<code>if (PecaOk_ImageK == 0)</code> por câmara, que grava só a imagem dessa
câmara (<code>NOK_Image2_...</code>).</p>
<p>Com <b>Guardar também a imagem marcada</b> (ligada por omissão) grava-se
ainda, ao lado, a imagem como se vê no ecrã: as caixas da inspeção com o
score e o selo OK/NOK com as verificações que falharam
(<code>NOK_..._marcada.png</code>). Serve para perceber depois <b>porque</b>
a peça foi rejeitada:</p>
<pre>if (PecaOk == 0)
    write_image (Image, 'png', 0, 'C:/nok/NOK_' + ...)
    write_marked_image (Image, 'png', 'C:/nok/NOK_' + ... + '_marcada')
endif</pre>
<p><code>write_marked_image (Image, Formato, Ficheiro)</code> também se escreve
à mão (categoria <b>Inspeção</b> do <i>Procurar</i>); usa as verificações
feitas até essa linha, por isso põe-se depois delas. Apagar esta linha no
programa desliga só a imagem marcada.</p>

<h3>Diferença para o Mín./Máx. da Medição</h3>
<p>Os limites Mín./Máx. da página <b>Medição</b> são um <b>filtro</b>: um
contorno fora deles é <i>ignorado</i> (não é medido nem mostrado). As
tolerâncias <b>avaliam</b> a peça: uma medida fora dos limites torna a peça
NOK.</p>
"""

def _anomaly_topic(name: str, operator: str, method: str) -> str:
    """Texto de ajuda de um método de anomalias (PatchCore/FastFlow)."""
    return f"""
<h2>{name} (deteção de anomalias)</h2>
<p>Aprende o aspeto de peças <b>boas</b> a partir de uma pasta de imagens sem
defeitos (<code>train_{method} ('pasta')</code>) e marca o que foge desse
normal. No programa:</p>
<pre>{operator} (Image [, ROI_A], Sensibilidade, ScoreMinimo, AnomalyMap [, AnomalyScore])</pre>
<ul>
<li><code>Sensibilidade</code> — multiplica o limiar aprendido no treino
(o desvio a partir do qual um píxel é anómalo): valores maiores marcam
<b>menos</b> regiões e só as mais fortes. Só decide o que se desenha e
conta em <code>AnomalyMap</code>.</li>
<li><code>ScoreMinimo</code> (0–100) — cada região tem um score (o número
de «Anomalia NN»): 70 no limiar, 100 a partir de 1,43× o limiar. Só contam
e se desenham as regiões com score ≥ ScoreMinimo; 0 = todas. Ex.: 85 ignora
as regiões fracas. Os programas antigos, sem ele, continuam a funcionar.</li>
<li><code>AnomalyMap</code> — o número de regiões anómalas (0 = nenhuma).</li>
<li><code>AnomalyScore</code> (opcional) — o maior desvio ao normal dentro
da ROI, em desvios-padrão (σ). Não depende da Sensibilidade. A aba Deteção
já o escreve; os programas antigos, sem ele, continuam a funcionar.</li>
</ul>
<h3>Decidir OK/NOK</h3>
<p>Na aba <b>Tolerâncias</b>, uma verificação de <code>AnomalyScore</code>
com o critério <b>Máximo (≤)</b>:</p>
<pre>verification ('Anomalia', Image, AnomalyScore, 'max', 3, 'none', 0, Ok_Anomalia)</pre>
<p>Ver o tópico <i>Tolerâncias (OK/NOK)</i>. Alternativa mais simples: <code>AnomalyMap</code> com
Máximo 0 (nenhuma região acima da Sensibilidade).</p>
"""


_CONFIGURACAO = """
<h2>Guardar / Importar configuração</h2>
<p>«Guardar configuração» grava num só ficheiro <code>.json</code> tudo o
que é preciso para voltar ao mesmo trabalho noutra altura ou noutro PC:</p>
<ul>
<li><b>Configuração</b> — os controlos de todas as abas, as ROIs, as
tabelas das Tolerâncias, Geometria e Caliper e o programa IoT;</li>
<li><b>Câmaras</b> — que câmaras ligar (1–4), os parâmetros das câmaras
GenICam e a calibração de cada câmara (os <code>.cti</code> são de cada PC e
não vão no ficheiro);</li>
<li><b>Imagens</b> — as imagens abertas, dentro do ficheiro;</li>
<li><b>Código da janela de programação</b> — tal como está escrito: o código
e os comentários escritos à mão, as linhas das abas alteradas e os
comentários apagados;</li>
<li>o ficheiro do <b>modelo YOLO</b> e as <b>pastas de treino</b> (PatchCore,
FastFlow) — só o caminho: os ficheiros têm de existir nesse sítio (ao
importar, avisa se faltarem).</li>
</ul>
<p>Não se guardam os resultados do Run, os contadores de peças, as imagens
NOK gravadas nem as sugestões cinzentas da aba aberta.</p>
<p>«Importar configuração» repõe tudo e põe o código no programa como se
fosse escrito à mão: as linhas das abas voltam a ficar ligadas às abas. Se
uma linha der erro, fica marcada no programa. Os ficheiros antigos (sem o
código) continuam a abrir.</p>
<p>«Limpar programa…» (no mesmo menu) remove tudo o que foi feito — abas,
ROIs, imagens, câmaras ligadas, código e resultados — e fica como acabado de
abrir. Pergunta antes se queres guardar a configuração. Ficam só as coisas
deste PC: a lista dos <code>.cti</code> e o tamanho da janela.</p>
"""


_YOLO = """
<h2>YOLO (deteção de objetos)</h2>
<p>Deteta objetos com um modelo YOLO (<code>.pt</code> / <code>.onnx</code>)
carregado pelo programa:</p>
<pre>read_yolo_model ('C:/modelos/modelo.pt')
detect_objects_yolo (Image [, ROI_A], MinScore, Detections [, MaxScore])</pre>
<ul>
<li><code>MinScore</code> — confiança mínima (%) para uma deteção contar.</li>
<li><code>Detections</code> — o número de objetos acima do MinScore.</li>
<li><code>MaxScore</code> (opcional) — a melhor confiança (%); <b>0 sem
deteções</b>. A aba Deteção já o escreve.</li>
</ul>
<h3>Decidir OK/NOK</h3>
<p>Na aba <b>Tolerâncias</b>: <code>MaxScore</code> com <b>Mínimo (≥)</b>
para exigir que o objeto esteja lá com confiança suficiente, ou
<code>Detections</code> com Mínimo/Máximo para exigir um número de objetos
(ex.: Máximo 0 se o modelo deteta defeitos):</p>
<pre>verification ('Confianca', Image, MaxScore, 'min', 80, 0, 'none', Ok_Confianca)</pre>
<p>Ver o tópico <i>Tolerâncias (OK/NOK)</i>.</p>
"""


FERRAMENTAS: dict[str, str] = {
    "Filtro gaussiano": "",
    "Filtro bilateral": "",
    "Difusão anisotrópica": "",
    "CLAHE": "",
    "Saturação": "",
    "Filtro Laplaciano": "",
    "ROI": (
        "<h2>ROI adaptativa</h2>"
        "<p>Uma ROI <b>adaptativa</b> fica presa à peça: quando a peça se "
        "desloca ou roda, a ROI acompanha-a e mantém a posição relativa a "
        "ela (como o <i>Fixture</i> do Cognex ou a pose do HALCON). A "
        "referência é a pose da peça no primeiro Run depois de desenhar a "
        "ROI.</p>"
        "<ul>"
        "<li>A pose da peça vem sempre do <b>centroide</b> (aba Centroide ou "
        "<code>detect_centroid</code>, que tem de estar no programa); o "
        "ângulo é o do eixo principal da forma.</li>"
        "<li><b>Centrar a ROI</b> — o "
        "Row/Column do <code>gen_roi</code> passam a ser "
        "<code>CentroidRow, CentroidColumn</code> (nas duas ROIs da área "
        "entre ROIs) e o <code>detect_centroid</code> tem de vir antes; "
        "senão o Run dá erro. Sem centrar, roda em torno do centro da peça "
        "e mantém a distância a ele.</li>"
        "<li>A ROI adaptativa acompanha sempre a posição <b>e a rotação</b> "
        "da peça.</li>"
        "</ul>"
        "<p>Quadrados e retângulos rodados passam a ser polígonos de 4 "
        "vértices (o código mostra-os com o Phi). Um círculo só muda de "
        "centro. A parte da ROI que sair da imagem não conta.</p>"
        "<h3>ROI no programa</h3>"
        "<p>Uma ROI desenhada aparece no programa como um <code>gen_roi</code> "
        "com os valores dentro da chamada (o mesmo que a aba Procurar escreve), "
        "ex.: <code>gen_roi (ROI_A, Image, 'fixa', 'nao_centrada', 'unica', "
        "'retangulo', 250, 250, 0, 160, 8)</code>. Mudar um valor na linha "
        "muda a ROI; mexer na ROI muda a linha.</p>"
        "<p><code>clear (ROI_A)</code> apaga a ROI, para um <code>gen_roi</code> "
        "seguinte a criar de novo — ex.: no fim de cada volta de um ciclo, para "
        "a voltar a criar noutra imagem. Uma ROI desenhada na aba só "
        "desaparece até ao fim do Run (depois volta ao desenho).</p>"
        "<p><b>Peças redondas ou simétricas</b> (ex.: uma roda dentada): a "
        "forma não diz o ângulo. O Centroide mostra «ângulo indefinido» e a "
        "ROI só se desloca; numa peça simétrica (ex.: um retângulo) o ângulo "
        "tem ±180° e escolhe-se o mais próximo do anterior.</p>"
    ),
    "Binarização": "",
    "Remoção de píxeis": "",
    "Dilatação/erosão": "",
    "Centroide": (
        "<h2>Centroide</h2>"
        "<p><code>detect_centroid (Image, CentroidRow, CentroidColumn, "
        "CentroidArea, CentroidPhi)</code> — centro da peça (círculo mínimo "
        "envolvente do objeto, binarização de Otsu) e o seu ângulo.</p>"
        "<p><b>CentroidPhi</b> (graus, positivo = anti-horário, como o Phi das "
        "ROIs): eixo principal pelos momentos de 2.ª ordem, "
        "θ = ½·atan2(2μ<sub>11</sub>, μ<sub>20</sub> − μ<sub>02</sub>); o "
        "sentido (θ ou θ + 180°) vem do momento de 3.ª ordem ao longo do eixo "
        "(para que lado está a massa). É 0 quando a forma não tem eixo "
        "principal (disco, quadrado, roda dentada). A 5.ª saída é opcional: "
        "o código antigo com 4 argumentos continua válido.</p>"
    ),
    "Blobs": (
        "<h2>Blobs</h2>"
        "<p>Cadeia gerada: <code>threshold</code> → <code>connection</code> → "
        "<code>select_shape (..., Cor, MaxBlobs, Metodo)</code> → deteção das "
        "arestas → <code>edges_to_contours (BlobEdges, Contours)</code> → "
        "[<code>union_adjacent_contours_xld</code>] → "
        "<code>fit_least_squares (..., FittedContours)</code> → "
        "[<code>union_collinear_contours_xld</code>] → "
        "<code>area_center_xld</code> / <code>length_xld</code>.</p>"
        "<p><b>Deteção das arestas</b> (aba Blobs, ou o Metodo do select_shape):</p>"
        "<ul><li><code>'canny_steger'</code>: "
        "<code>canny_steger_edges (Image, SelectedRegions, BlobEdges)</code></li>"
        "<li><code>'roberts_zernike'</code>: "
        "<code>roberts_zernike_edges (Image, SelectedRegions, BlobEdges, τ_R, δ)</code></li></ul>"
        "<p><b>Contours</b>: o contorno inicial, tal como o método de deteção o dá "
        "(os pontos ligados junto à região de cada blob, dilatada 3,5 px, como o "
        "reduce_domain do HALCON). Um contorno aberto fica aberto.</p>"
        "<p><b>union_adjacent_contours_xld</b> (só no código, sem opção na aba): "
        "une os troços com falhas pequenas (≤ FalhaMaxAbs px e ≤ FalhaMaxRel do "
        "troço) que seguem o bordo do blob, antes do ajuste.</p>"
        "<p><b>union_collinear_contours_xld</b> (opção «Ajuste de segmentos de reta», "
        "a mesma da página «Medição» das Medições, com os mesmos parâmetros): depois do "
        "ajuste, junta as retas seguidas que são a mesma reta (ex.: o "
        "lado de uma tampa partido em duas por um degrau de 1–2 px na aresta) e ajusta "
        "uma só reta aos pontos das duas: ângulo ≤ AnguloMax (graus), pontas a ≤ "
        "DesvioMax px da outra reta, falha ≤ FalhaMaxAbs px e ≤ FalhaMaxRel × a mais "
        "longa. O resultado fica em <code>UnionFittedContours</code>, e com a opção o "
        "<code>area_center_xld</code> e o <code>length_xld</code> medem-no.</p>"
        "<p><b>FittedContours</b>: os contornos ajustados por mínimos quadrados "
        "(retas e arcos), de onde vêm a área, o perímetro e o centro (BlobRow, "
        "BlobColumn: centro de massa do contorno ajustado, subpíxel, menos os "
        "furos; é onde fica a cruz vermelha). Se nenhum contorno fica fechado "
        "com a área do blob, os troços que correm junto ao bordo da região "
        "(o contorno partido em vários, ou um só aberto) são ajustados JUNTOS, "
        "pela ordem do bordo, como um contorno fechado, sem acrescentar pontos: "
        "um lado partido fica uma só reta com os pontos dos dois troços; um canto "
        "em falta (também arredondado) é a interseção das primitivas vizinhas; "
        "num círculo, o arco ajustado passa a falha (a falha não entra em nenhuma reta "
        "nem arco: os lados à volta cortam-se nela). Um troço repetido ao lado "
        "de outro mais longo (a aresta da parede) fica de fora. Aceite só se, em "
        "cada falha, o contorno ajustado (reta ou arco) seguir o bordo da região "
        "a ≤ 3 px (descontado o desvio que os pontos detetados já têm do bordo, "
        "que depende do threshold) e se o contorno ajustado que fecha a falha "
        "(até ao vértice) não se afastar mais de 10 px do bordo (o canto vivo de um "
        "canto arredondado em falta; não o vértice longe de um lado inteiro em "
        "falta); senão tenta-se cada troço sozinho (fechado só se ficar com a área "
        "do blob) e, se não "
        "fechar, o blob fica sem área nem perímetro. Com o blob fechado, só os "
        "contornos fechados ficam em FittedContours (os troços abertos que sobram, "
        "ex.: a outra aresta da parede, apareciam como retas soltas). Um contorno "
        "que dá mais de uma volta (furo com a parede à vista: a ligação passa da "
        "aresta da abertura para a da face, em espiral) é ajustado como fechado: "
        "a 1.ª volta ou a última, a de menor erro quadrático médio.</p>"
        "<p>Trocar o método, τ_R ou δ na linha da deteção, ou o Metodo no "
        "select_shape, atualiza a aba.</p>"
    ),
    "Medições": "",
    "Geometria": _GEOMETRIA,
    "Caliper": _CALIPER,
    "Tolerâncias (OK/NOK)": _TOLERANCIAS,
    "YOLO": _YOLO,
    "Guardar configuração": _CONFIGURACAO,
    "Pattern matching": (
        "<h2>Pattern matching</h2><p>A aba «Pattern matching» usa o "
        "<b>Shape matching</b> (Shape-Based Matching). Vê o tópico "
        "«Shape matching» para a explicação e todos os parâmetros.</p>"
    ),
    "Shape matching": _SHAPE_MATCHING,
    "PatchCore": _anomaly_topic("PatchCore", "anomaly_patchcore", "patchcore"),
    "FastFlow": _anomaly_topic("FastFlow", "anomaly_fastflow", "fastflow"),
    "Códigos": "",
    "Calibração": "",
    "Blocos": "",
}


# ----------------------------------------------------------------------
# FUNÇÕES — geradas do catálogo (catalogo_funcoes.FUNCTIONS) mais as que o
# Run conhece mas não estão no catálogo. NOTAS: aspetos a ter, por função.
# ----------------------------------------------------------------------
_EXTRA: list[Function] = [
    Function("grab_image", "Adquirir imagem da câmara", "Imagem",
             "Lê uma imagem da câmara. Num ciclo, cada chamada traz uma imagem nova.",
             [P("Imagem", "out", "Image"), P("AcqHandle", "expr", "AcqHandle1", help="Câmara N")]),
    Function("set_framegrabber_param", "Escrever parâmetro da câmara GenICam", "Imagem",
             "Escreve um parâmetro GenICam (ExposureTime, Gain, AcquisitionFrameRate, "
             "PixelFormat, TriggerMode...) da câmara industrial 2, 3 ou 4.",
             [P("AcqHandle", "expr", "AcqHandle2", help="Câmara 2, 3 ou 4"),
              P("Parametro", "text", "ExposureTime"), P("Valor", "expr", "5000")]),
    Function("get_framegrabber_param", "Ler parâmetro da câmara GenICam", "Imagem",
             "Lê um parâmetro GenICam da câmara industrial 2, 3 ou 4.",
             [P("AcqHandle", "expr", "AcqHandle2", help="Câmara 2, 3 ou 4"),
              P("Parametro", "text", "ExposureTime"), P("Valor", "out", "Valor")]),
    Function("freeze_image", "Congelar a câmara", "Imagem",
             "Congela a imagem da câmara ligada.", [P("AcqHandle", "expr", "AcqHandle1")]),
    Function("unfreeze_image", "Descongelar a câmara", "Imagem",
             "Volta ao live da câmara.", [P("AcqHandle", "expr", "AcqHandle1")]),
    Function("undistort_image", "Corrigir a distorção da lente", "Imagem",
             "Imagem corrigida com a calibração da câmara.",
             [_IMG, P("ImagemCorrigida", "out", "ImageCorr"),
              P("CamParam", "expr", "CamParam", help="Opcional")]),
    Function("clear_obj", "Apagar uma variável icónica", "Imagem",
             "Apaga a variável (imagem, região...).", [P("Variavel", "image", "Image")]),
    Function("clear_measurements", "Apagar as medições", "Medições",
             "Limpa os resultados das medições.", []),
    Function("create_scaled_shape_model_xld", "Criar modelo de contornos com escala",
             "Shape matching",
             "Como create_shape_model_xld, com escala.",
             [P("Contornos", "image", "Contours"), P("NumLevels", "expr", "'auto'"),
              P("AngleStart", "num", "rad(-180)"), P("AngleExtent", "num", "rad(360)"),
              P("AngleStep", "expr", "'auto'"), P("ScaleMin", "num", "0.9"),
              P("ScaleMax", "num", "1.1"), P("ScaleStep", "expr", "'auto'"),
              P("Optimization", "expr", "'auto'"), P("Metric", "expr", "'ignore_local_polarity'"),
              P("MinContrast", "num", "10"), P("ModelID", "out", "ModelID")]),
    Function("train_patchcore", "Treinar PatchCore", "Inspeção",
             "Treina o PatchCore com as imagens boas de uma pasta.",
             [P("Pasta", "file", "", help="Imagens OK; vazio = pergunta")]),
    Function("train_fastflow", "Treinar FastFlow", "Inspeção",
             "Treina o FastFlow com as imagens boas de uma pasta.",
             [P("Pasta", "file", "", help="Imagens OK; vazio = pergunta")]),
    Function("dev_display_anomaly", "Janela das anomalias", "Imagem",
             "Abre a deteção e o mapa de calor do PatchCore / FastFlow.", []),
    Function("dev_display_training", "Janela das imagens de treino", "Imagem",
             "Mostra as imagens aprendidas no treino (◀ ▶ para mudar).", []),
    Function("for", "Ciclo for", "Controlo",
             "Repete as linhas até endfor.",
             [P("Variavel", "out", "i"), P("Inicio", "num", "1"),
              P("Fim", "num", "10"), P("Passo", "num", "1", help="by; opcional")]),
    Function("while", "Ciclo while", "Controlo",
             "Repete as linhas até endwhile enquanto a condição for verdadeira.",
             [P("Condicao", "expr", "i < 10")]),
    Function("if", "Condição if", "Controlo",
             "Corre as linhas até endif (ou else / elseif) se a condição for verdadeira.",
             [P("Condicao", "expr", "PecaOk == 0")]),
]

_SIGNATURES = {
    "for": "for i := 1 to 10 by 1 … endfor",
    "while": "while (i < 10) … endwhile",
    "if": "if (Cond) … elseif (Cond) … else … endif",
    "append": "Lista.append(Valor)  ou  append (Lista, Valor)",
}

NOTAS: dict[str, list[str]] = {
    "read_image": ["Com uma pasta: abre todas (Image1, Image2…, por nome)."],
    "grab_image": ["1.º grab_image usa a imagem já mostrada.",
                   "Sem câmara, passa à imagem aberta seguinte.",
                   "AcqHandle1 é sempre a webcam / USB; 2–4 podem ser GenICam."],
    "set_framegrabber_param": [
        "Só câmaras GenICam (2–4): a 1 é a webcam.",
        "Câmara desligada: o valor fica guardado e é escrito ao ligar.",
        "PixelFormat/Width/Height param e retomam a aquisição."],
    "get_framegrabber_param": [
        "Câmara desligada: devolve o valor guardado (se houver)."],
    "gen_roi": ["Mudar a linha muda a ROI e vice-versa.",
                "adaptativa: segue o centroide (detect_centroid antes)."],
    "clear": ["ROI desenhada na aba só desaparece até ao fim do Run."],
    "dev_display": ["Verificacao → janela Tolerâncias.",
                    "ContornosMedidos → lista dos contornos medidos.",
                    "Leitura → resultado da leitura de códigos.",
                    "Variável inexistente → erro nessa linha."],
    "dev_display_update": ["Num ciclo acumula as verificações de cada volta."],
    "dev_display_contornos": ["Depois do measure_polygon; N = «Contorno N».",
                              "A1, A2... = EdgeLengthsN[0], [1], ..."],
    "dev_display_shape_matching_results": [
        "Cor: red, green, blue, yellow, cyan, magenta, white."],
    "dev_display_anomaly": ["Depois de anomaly_patchcore / anomaly_fastflow.",
                            "OK/NOK só se houver verification do score."],
    "dev_display_training": ["Depois de train_*; não precisa de imagem."],
    "dev_clear_window": ["A imagem fica; só apaga os desenhos anteriores."],
    "train_patchcore": ["Já treinado com a mesma pasta → não treina de novo.",
                        "O Run espera pelo fim do treino."],
    "train_fastflow": ["Já treinado com a mesma pasta → não treina de novo.",
                       "O Run espera pelo fim do treino."],
    "anomaly_patchcore": ["Precisa de train_patchcore antes."],
    "train_defects_3d": ["Treina com as nuvens (.ply) da pasta de treino.",
                         "Já treinado com os mesmos dados → não treina de novo.",
                         "'estatistico' precisa de 5 ou mais peças boas, sempre na mesma posição.",
                         "'pose_livre': peças pousadas numa base, em qualquer rotação."],
    "train_views_3d": ["Depois de train_defects_3d com 'pose_livre'.",
                       "Vistas: 1, 3 ou 6. Já treinado com o mesmo modelo → não treina de novo.",
                       "Sem esta linha, o find_defects_3d não usa o modelo de vistas."],
    "dev_display_training_3d": ["Depois de train_defects_3d; não precisa de imagem.",
                                "◀ ▶ (ou as setas) mudam de peça boa."],
    "dev_display_defects_3d": ["Depois de find_defects_3d.",
                               "Num ciclo, ◀ ▶ percorrem os resultados do Run."],
    "dev_display_point_cloud_3d": ["Depois de find_defects_3d.",
                                   "Esquerdo roda, direito desloca, roda faz zoom;",
                                   "duplo clique repõe a vista."],
    "find_defects_3d": ["Precisa de train_defects_3d antes.",
                        "Image = imagem RGB aberta; a nuvem é o .ply com o mesmo nome",
                        "(peca_rgb.png → peca_nuvem.ply). Os defeitos ficam desenhados nela."],
    "anomaly_fastflow": ["Precisa de train_fastflow antes."],
    "verification": ["Criterio: 'tol', 'min' (>= Nominal) ou 'max' (<= Nominal).",
                     "'none' numa tolerância = sem limite desse lado.",
                     "check_tolerance / set_check_group (antigos) ainda funcionam."],
    "detect_objects_yolo": ["Precisa de read_yolo_model antes."],
    "find_shape_model": ["Precisa de ModelID (create_shape_model…)."],
    "undistort_image": ["Precisa de calibração ligada (aba Calibração)."],
    "close_measure": ["Fechar cada sonda no fim."],
}

_KIND = {
    "image": "entrada", "roi": "ROI", "roi_opt": "ROI opcional (vazio = imagem toda)",
    "out": "saída", "num": "número ou variável", "expr": "valor", "list": "lista",
    "choice": "opção", "text": "texto", "file": "caminho",
    "metric": "ativa, mínimo, máximo (-1 = sem limite)",
}

_DISPLAY_GROUP = "dev_display"


def _signature(function: Function, params: list[Param]) -> str:
    """Assinatura do operador (nome e parâmetros) para a ajuda."""
    if function.name in _SIGNATURES:
        return _SIGNATURES[function.name]
    return f"{function.name} ({', '.join(p.name for p in params)})"


def _function_html(function: Function) -> str:
    """Página HTML da ajuda de um operador."""
    params = function.parameters({})
    rows = []
    for p in params:
        info = p.help or _KIND.get(p.kind, "")
        if p.options:
            info += (" — " if info else "") + ", ".join(p.options)
        if p.unit:
            info += f" ({'px²/mm²' if p.unit == 'area' else 'px/mm' if p.unit == 'length' else p.unit})"
        if p.default and p.kind not in ("choice",):
            info += f"; ex.: <code>{escape(p.default)}</code>"
        rows.append(f"<li><code>{escape(p.name)}</code> — {info}</li>")
    html = [
        f"<h2>{escape(function.name)}</h2>",
        f"<pre>{escape(_signature(function, params))}</pre>",
        f"<p>{escape(function.description)}</p>",
    ]
    if rows:
        html.append("<h3>Variáveis</h3><ul>" + "".join(rows) + "</ul>")
    notes = NOTAS.get(function.name)
    if notes:
        html.append("<h3>Ter em conta</h3><ul>"
                    + "".join(f"<li>{escape(n)}</li>" for n in notes) + "</ul>")
    return "".join(html)


def _function_groups() -> dict[str, list[Function]]:
    """Grupo → funções (dev_display* juntas no grupo dev_display)."""
    groups: dict[str, list[Function]] = {}
    for function in FUNCTIONS + _EXTRA:
        group = _DISPLAY_GROUP if function.name.startswith("dev_") else function.group
        groups.setdefault(group, []).append(function)
    for functions in groups.values():
        functions.sort(key=lambda f: f.name)
    return groups


FUNCOES: dict[str, str] = {
    f.name: _function_html(f) for fs in _function_groups().values() for f in fs
}

_PLACEHOLDER = (
    "<h2>{title}</h2>"
    "<p style='color:#888;'><i>Documentação por escrever.</i></p>"
)


class _TopicList(QWidget):
    """Campo «Find» + árvore de tópicos (uma aba da ajuda).

    `groups`: grupo → nomes; um só grupo vazio ("") = lista simples.
    """

    def __init__(self, groups: dict[str, list[str]]):
        super().__init__()
        self.find = QLineEdit()
        self.find.setPlaceholderText("Procurar...")
        self.find.setClearButtonEnabled(True)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        flat = list(groups) == [""]
        self.tree.setRootIsDecorated(not flat)
        for group, names in groups.items():
            parent = self.tree.invisibleRootItem()
            if not flat:
                parent = QTreeWidgetItem(self.tree, [group])
                parent.setFlags(Qt.ItemIsEnabled)
                font = parent.font(0)
                font.setBold(True)
                parent.setFont(0, font)
            for name in names:
                QTreeWidgetItem(parent, [name]).setData(0, Qt.UserRole, name)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addWidget(QLabel("Find:"))
        layout.addWidget(self.find)
        layout.addWidget(self.tree, 1)

        self.find.textChanged.connect(self._filter)

    def current_topic(self) -> str | None:
        """Tópico selecionado (ou None)."""
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else None

    def _filter(self, text: str):
        """Mostra só os tópicos que contêm o texto procurado."""
        text = text.strip().lower()
        root = self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            top = root.child(i)
            if top.childCount() == 0:           # lista simples
                top.setHidden(bool(text) and text not in top.text(0).lower())
                continue
            in_group = text in top.text(0).lower()
            shown = 0
            for j in range(top.childCount()):
                child = top.child(j)
                hide = bool(text) and not in_group and text not in child.text(0).lower()
                child.setHidden(hide)
                shown += not hide
            top.setHidden(shown == 0)
            top.setExpanded(bool(text) and shown > 0)


class HelpWindow(QDialog):
    """Janela independente: abas à esquerda, documentação à direita."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Help")
        self.setMinimumSize(640, 400)
        self.resize(1000, 600)

        self._docs = {"Ferramentas": FERRAMENTAS, "Funções": FUNCOES}
        trees = {
            "Ferramentas": {"": sorted(FERRAMENTAS, key=str.lower)},
            "Funções": {
                group: [f.name for f in functions]
                for group, functions in _function_groups().items()
            },
        }
        self.tabs = QTabWidget()
        self._lists: dict[str, _TopicList] = {}
        for tab_name, groups in trees.items():
            panel = _TopicList(groups)
            panel.tree.currentItemChanged.connect(
                lambda item, _old, t=tab_name: self._show_topic(
                    t, item.data(0, Qt.UserRole) if item is not None else None
                )
            )
            self._lists[tab_name] = panel
            self.tabs.addTab(panel, tab_name)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self.viewer = QTextBrowser()
        self.viewer.setOpenExternalLinks(True)
        self.viewer.setHtml(
            "<h2>Help</h2><p>Escolhe uma ferramenta ou uma função na lista "
            "à esquerda.</p>"
        )

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.tabs)
        splitter.addWidget(self.viewer)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 720])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

    # ------------------------------------------------------------------
    def _show_topic(self, tab_name: str, name: str | None):
        """Mostra o texto do tópico escolhido."""
        if not name:
            return
        html = self._docs[tab_name].get(name, "")
        self.viewer.setHtml(html or _PLACEHOLDER.format(title=name))

    def _on_tab_changed(self, index: int):
        """Mudou o separador da ajuda: mostra o tópico selecionado nele."""
        tab_name = self.tabs.tabText(index)
        name = self._lists[tab_name].current_topic()
        if name:
            self._show_topic(tab_name, name)
        else:
            self.viewer.setHtml(
                f"<h2>{tab_name}</h2><p>Escolhe um item na lista.</p>"
            )
