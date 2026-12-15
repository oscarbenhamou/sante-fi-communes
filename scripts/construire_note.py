"""Note de synthèse, 2 pages, mise en page sobre à deux colonnes (marges de 1,5 cm, corps 10 pt)."""
import sys
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
                                TableStyle, NextPageTemplate, FrameBreak, KeepTogether, CondPageBreak)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from PIL import Image as PI

D = "/usr/share/fonts/truetype/google-fonts/ofl/firasans/"
for n, f in [("F", "Regular"), ("F-B", "SemiBold"), ("F-I", "Italic"), ("F-BI", "SemiBoldItalic")]:
    pdfmetrics.registerFont(TTFont(n, D + f"FiraSans-{f}.ttf"))
addMapping("F", 0, 0, "F"); addMapping("F", 1, 0, "F-B"); addMapping("F", 0, 1, "F-I"); addMapping("F", 1, 1, "F-BI")

GD = colors.HexColor("#003D25"); G = colors.HexColor("#2B7758"); GL = colors.HexColor("#8BB79A")
GLL = colors.HexColor("#EEF4F0"); OR = colors.HexColor("#D38742")
W, H = A4
ML = 42.6; COL = 237.4; GUT = 35.0; X2 = ML + COL + GUT
CORPS = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
INT = CORPS * 1.39
TITRE = "Prédire la santé financière des communes :<br/>modèle entraîné ou modèle de fondation ?"


def st(**k):
    b = dict(fontName="F", fontSize=CORPS, leading=INT, textColor=colors.black, alignment=TA_JUSTIFY, spaceAfter=CORPS * 0.6)
    b.update(k)
    return ParagraphStyle("x", **b)


P = st()
PU = st(leftIndent=12, bulletIndent=2, spaceAfter=2)
SEC = st(fontName="F-B", textColor=GD, alignment=0, spaceBefore=4, spaceAfter=5, keepWithNext=1)
SOUS = st(fontName="F-B", textColor=G, alignment=0, spaceAfter=3, keepWithNext=1)
RES = st(fontName="F-B", fontSize=CORPS, leading=INT, spaceAfter=4)
CAP = st(fontName="F-B", fontSize=8, leading=10, textColor=GD, alignment=0, spaceAfter=3)
SRC = st(fontSize=7, leading=8.8, textColor=colors.HexColor("#333333"), spaceAfter=7)
TB = lambda b=False: st(fontName="F-B" if b else "F", fontSize=7.6, leading=9.2, alignment=0, spaceAfter=0)


def sec(t):  # titres de section : gras, vert foncé, soulignés
    return Paragraph(f"<u>{t}</u>", SEC)


def img(path, w):
    a, b = PI.open(path).size
    return Image(path, width=w, height=w * b / a)


def cadre(i, w=COL):
    t = Table([[i]], colWidths=[w])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), .4, colors.HexColor("#BBBBBB")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1),
                           ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    return t


def puces(items, style=PU):
    return [Paragraph(i, style, bulletText="•") for i in items]


def tableau(data, largeurs, gras_ligne=None):
    rows = [[Paragraph(v, TB(i == 0 or i == gras_ligne)) for v in r] for i, r in enumerate(data)]
    t = Table(rows, colWidths=largeurs)
    sty = [("LINEBELOW", (0, 0), (-1, 0), .8, GD), ("LINEBELOW", (0, 1), (-1, -1), .3, GL),
           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2),
           ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]
    if gras_ligne is not None:
        sty.append(("BACKGROUND", (0, gras_ligne), (-1, gras_ligne), GLL))
    t.setStyle(TableStyle(sty))
    return t


# ---------------------------------------------------------------- synthèse (encadré vert clair)
synthese = [
    Paragraph("Sur 11 campagnes simulées (2015 à 2025), parmi les 100 communes que le modèle juge les plus à risque, 78 sont en "
              "moyenne réellement en difficulté l'année suivante, contre 46 avec un barème expert et 30 en reprenant la situation actuelle.", RES),
    Paragraph("Le modèle repère aussi des communes encore saines qui vont basculer : sur 300 alertes de ce type, environ 125 se "
              "confirment, contre 69 avec le barème. C'est l'apport propre d'un modèle prédictif. Le modèle de fondation TimesFM 2.5 "
              "(Google), appliqué sans entraînement, fait moins bien : apprendre sur les 35 000 communes à la fois l'emporte. Le tout "
              "est livré dans une application qui traduit chaque chiffre en langage clair, pour le bureau métier comme pour les conseillers.",
              st(fontName="F-B", spaceAfter=0)),
]
encadre = Table([[synthese]], colWidths=[W])
encadre.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), GL), ("LEFTPADDING", (0, 0), (-1, -1), ML),
                             ("RIGHTPADDING", (0, 0), (-1, -1), W - X2 - COL), ("TOPPADDING", (0, 0), (-1, -1), 9),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
_, H_ENC = encadre.wrap(W, H)
Y_BANDE_HAUT, Y_BANDE_BAS = H - 156, H - 217          # bande de titre, comme la référence
Y_COL1_HAUT = Y_BANDE_BAS - H_ENC - 18
BAS = 46


# ---------------------------------------------------------------- décor des pages
def pastille(c, n):
    c.setFillColor(G); c.circle(W / 2, 22, 9, stroke=0, fill=1)
    c.setFillColor(colors.white); c.setFont("F-B", 8.5); c.drawCentredString(W / 2, 19, str(n))


def page1(c, doc):
    c.saveState()
    c.setFillColor(G); c.setFont("F-B", 14); c.drawRightString(W - 42.9, H - 70, "Note de synthèse")
    c.setFont("F-BI", 14); c.drawRightString(W - 42.9, H - 87, "Décembre 2026")
    c.setFillColor(GD); c.setFont("F-B", 8); c.drawString(ML, H - 70, "Démonstrateur personnel, non officiel")
    c.setFont("F", 8); c.drawString(ML, H - 81, "Données publiques OFGL (balances comptables DGFiP)")
    c.setFillColor(G); c.rect(0, Y_BANDE_BAS, W, Y_BANDE_HAUT - Y_BANDE_BAS, stroke=0, fill=1)
    tp = Paragraph(TITRE, st(fontName="F-B", fontSize=18, leading=22, textColor=colors.white, alignment=TA_CENTER))
    _, h = tp.wrap(W - 2 * ML, 100); tp.drawOn(c, ML, (Y_BANDE_HAUT + Y_BANDE_BAS) / 2 - h / 2 - 1)
    pastille(c, 1); c.restoreState()


def page2(c, doc):
    c.saveState()
    c.setFillColor(G); c.rect(0, H - 57, W, 57, stroke=0, fill=1)
    tp = Paragraph(TITRE, st(fontName="F-B", fontSize=14, leading=17, textColor=colors.white, alignment=TA_CENTER))
    _, h = tp.wrap(W - 2 * ML, 60); tp.drawOn(c, ML, H - 57 / 2 - h / 2 - 1)
    pastille(c, doc.page); c.restoreState()


f_enc = Frame(0, Y_BANDE_BAS - H_ENC - 2, W, H_ENC + 2, id="enc", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
f_a = Frame(ML, BAS, COL, Y_COL1_HAUT - BAS, id="a", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
f_b = Frame(X2, BAS, COL, Y_COL1_HAUT - BAS, id="b", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
H2 = H - 57 - 22
f_c = Frame(ML, BAS, COL, H2 - BAS, id="c", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
f_d = Frame(X2, BAS, COL, H2 - BAS, id="d", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

doc = BaseDocTemplate("synthese.pdf", pagesize=A4, title="Prédire la santé financière des communes – note de synthèse",
                      author="Oscar Benhamou", leftMargin=ML, rightMargin=W - X2 - COL, topMargin=57, bottomMargin=BAS)
doc.addPageTemplates([PageTemplate("p1", [f_enc, f_a, f_b], onPage=page1),
                      PageTemplate("p2", [f_c, f_d], onPage=page2)])

s = [NextPageTemplate("p2"), encadre, FrameBreak()]

# ---------------------------------------------------------------- page 1, colonnes
s += [sec("La question et la définition retenue"),
      Paragraph("Classer les communes selon leur risque d'être <b>en difficulté</b> l'année suivante et dans trois ans. Une commune est "
                "en difficulté quand son <b>épargne brute est négative</b> ou qu'il lui faudrait <b>plus de 12 ans d'épargne pour "
                "rembourser sa dette</b> : c'est le plafond national de référence des communes (art. 29 de la loi n° 2018-32 de "
                "programmation des finances publiques). Environ 12 % des communes sont dans ce cas chaque année.", P),
      sec("Données et méthode")]
s += puces([
    "<b>Données</b> : comptes des communes de l'OFGL 2012-2025 (budget principal), 488 000 comptes commune × année. Contrôle : "
    "l'épargne brute totale reconstituée (14,62 Md€ en 2025) coïncide avec le rapport 2026 de l'OFGL.",
    "<b>Variables</b> : 16 ratios regroupés par mécanisme économique (marge, dette, rigidité des charges, dotations, trésorerie), "
    "leur évolution et le contexte.",
    "<b>Test honnête</b> : chaque année passée, le modèle n'apprend que ce qui était connu à cette date, puis ses alertes sont "
    "confrontées à la réalité.",
    "<b>Méthodes comparées</b> : situation actuelle ; barème expert par points (ce n'est pas l'outil SCORE) ; régression "
    "logistique ; LightGBM ; TimesFM 2.5."])
s += [Spacer(1, 4),
      KeepTogether([sec("Le modèle garde son avance chaque année, y compris pendant les chocs"), Paragraph("Graphique 1 : sur 100 alertes, nombre de communes réellement en difficulté l'année suivante", CAP),
                    img("graphique_igf.png", COL),
                    Paragraph("<i>Source : calculs de l'auteur, données OFGL 2012-2025, validation temporelle (prévision à 1 an). "
                              "Lecture : en 2020, année du Covid, 88 des 100 communes signalées par le modèle étaient effectivement "
                              "en difficulté.</i>", SRC)])]
t1 = tableau([["Méthode", "Note globale<br/>(AUC-PR)", "Sur 100<br/>alertes", "Sur 500<br/>alertes", "Encore saines<br/>(AUC-PR)", "À 3 ans<br/>(sur 100)"],
              ["Hasard", "0,12", "12", "12", "0,08", "11"], ["Situation actuelle", "0,29", "30", "36", "0,14", "25"],
              ["Barème expert", "0,30", "46", "45", "0,15", "32"], ["Régression logistique", "0,38", "64", "61", "0,21", "41"],
              ["LightGBM", "0,42", "78", "70", "0,24", "56"]], [62, 39, 33, 33, 38, 32.4], gras_ligne=5)
s += [KeepTogether([Paragraph("Tableau 1 : comparaison des méthodes (moyennes sur 11 années de test, 7 à trois ans)", CAP), t1, Spacer(1, 3),
                    Paragraph("<i>Source : calculs de l'auteur. AUC-PR : qualité de tout le classement (1 = parfait). Intervalles de "
                              "confiance à 95 % (bootstrap apparié, 500 tirages) : sur 100 alertes, 78 [76 ; 81] pour LightGBM contre "
                              "46 [42 ; 48] pour le barème, soit 32 vraies difficultés de plus [29 ; 37] ; avance significative à 1 an "
                              "comme à 3 ans. Un risque annoncé de 30 % correspond bien à 3 communes sur 10.</i>", SRC)])]

# ---------------------------------------------------------------- modèle de fondation
s += [sec("Modèle de fondation ou modèle entraîné sur toutes les communes ?"),
      Paragraph("Un modèle de fondation pré-entraîné suffit-il à prévoir une commune à partir de sa seule histoire ? <b>TimesFM 2.5</b> "
                "(licence Apache 2.0 ; la version 3, sous licence non commerciale, est écartée) prévoit, sans aucun entraînement, "
                "l'épargne brute et la dette de chaque commune, avec des quantiles. Le risque est lu sur cette distribution : probabilité "
                "que l'épargne passe sous la dette divisée par 12, ce qui est exactement la définition retenue. Il est comparé à LightGBM "
                "et à la situation actuelle <b>sur le même échantillon de 1 000 communes et la même date de prévision</b>.", P)]
t2 = tableau([["AUC-PR / sur 100 alertes", "Prévision de 2024<br/>(à 1 an)", "Prévision de 2025<br/>(à 3 ans)"],
              ["Hasard (taux de base)", "0,11", "0,12"],
              ["Situation actuelle", "0,21 / 29", "0,18 / 24"],
              ["TimesFM 2.5 sans entraînement", "0,28 / 35", "0,18 / 23"],
              ["LightGBM", "0,38 / 38", "0,22 / 24"]], [117.4, 60, 60], gras_ligne=4)
s += [KeepTogether([Paragraph("Tableau 2 : TimesFM 2.5 sans entraînement, comparé au modèle entraîné (même échantillon de 1 000 communes)", CAP), t2, Spacer(1, 3),
                    Paragraph("<i>Source : calculs de l'auteur. Lecture : TimesFM prévoit mieux les montants d'épargne brute que la "
                              "méthode naïve (erreur moyenne de 92 600 € contre 100 000 € à 1 an), mais classe moins bien les communes "
                              "à risque que LightGBM.</i>", SRC)]),
      Paragraph("Avec 8 à 14 points annuels par commune, l'information utile est surtout <b>transversale</b> (comparer les communes "
                "entre elles), ce qu'un modèle appliqué série par série ne voit pas. Piste : utiliser les prévisions de TimesFM comme "
                "variables de LightGBM (modèle hybride), et étendre le test à plusieurs dates et à d'autres modèles de fondation.", P)]

# ---------------------------------------------------------------- utiliser l'outil
s += [sec("Utiliser l'outil : deux publics, deux questions"),
      Paragraph("Pour le bureau métier : préparer la campagne du réseau d'alerte.", SOUS),
      KeepTogether([Paragraph("Figure 1 : l'onglet « Préparer la campagne » (mode anticipation, 300 communes)", CAP),
                    cadre(img("campagne.png", COL - 4)), Spacer(1, 6)])]
s += puces([
    "<b>On choisit le nombre de communes</b> que le réseau peut examiner. L'outil annonce combien seront de vraies difficultés, avec "
    "la fourchette observée les années passées, et ce qu'aurait donné un barème classique.",
    "<b>Mode « anticipation »</b> : ne proposer que des communes encore saines, pour agir avant que la difficulté soit visible dans les "
    "comptes. La liste se télécharge, avec sa <b>répartition par département et par taille</b> et la part des communes <b>nouvelles "
    "par rapport à l'an dernier</b>."])
s += [Spacer(1, 4), Paragraph("Pour le conseiller : comprendre une commune.", SOUS),
      KeepTogether([Paragraph("Figure 2 : la fiche commune (exemple : une commune de 434 habitants)", CAP),
                    cadre(img("fiche.png", COL - 4)), Spacer(1, 6)])]
s += puces([
    "<b>La réponse d'abord</b> : un niveau d'alerte (<font color='#CE0500'><b>Alerte</b></font> ≥ 50 %, <font color='#B34000'><b>À "
    "surveiller</b></font> 25 à 50 %, <font color='#18753C'><b>Pas d'alerte</b></font>) et un risque traduit : « 87 % » se lit « environ 9 "
    "communes sur 10 de profil comparable ont été en difficulté ».",
    "<b>La situation en phrases</b>, comparée aux communes de même taille, puis l'<b>effet de ciseaux</b> recettes / dépenses et la dette "
    "face au plafond de 12 ans. <b>Points à vérifier en priorité</b> : les facteurs qui poussent le score (méthode SHAP) sont traduits "
    "en questions d'analyste."])
enc = [Paragraph("Ce que l'outil ne fait pas", st(fontName="F-B", textColor=GD, alignment=0, spaceAfter=3))] + puces([
    "Il ne décide pas : une alerte est un <b>signal à vérifier</b> par une analyse financière. Les scores ne doivent pas être publiés, "
    "une inscription au réseau d'alerte ayant des conséquences.",
    "Il ne connaît que les comptes passés du budget principal : ni les projets en cours, ni les budgets annexes, ni les décisions récentes.",
    "Les facteurs expliquent le modèle, pas les causes. Sur une seule année, la situation des petites communes est instable : une "
    "version « difficulté durable » (deux années de suite) est fournie, plus fiable (6 fois mieux que le hasard)."],
    st(fontSize=CORPS - 1, leading=(CORPS - 1) * 1.35, leftIndent=10, bulletIndent=1, spaceAfter=2))
e = Table([[enc]], colWidths=[COL])
e.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), GLL), ("LINEBEFORE", (0, 0), (0, -1), 2.5, OR),
                       ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                       ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
s += [Spacer(1, 6), e, Spacer(1, 7),
      Paragraph("<b>Reproduire et aller plus loin.</b> Tout le pipeline se relance en quelques commandes et l'application intègre une "
                "nouvelle année de comptes en un clic, avec contrôle de complétude. Prochaines étapes : comparaison avec l'outil SCORE "
                "réel, modèle hybride (prévisions TimesFM comme variables du modèle), analyse par strate.", P),
      Paragraph("<i>Auteur : Oscar Benhamou, élève-ingénieur (CentraleSupélec), projet préparé pour le stage DGFiP « Prédire la santé "
                "financière des collectivités » (DTNum, en appui du bureau GP2A). Note publiée sous sa seule responsabilité. "
                "Code et journal des décisions : github.com/oscarbenhamou/sante-fi-communes</i>", st(fontSize=7, leading=8.8, alignment=0))]

doc.build(s)
from pypdf import PdfReader
print("corps", CORPS, "pages:", len(PdfReader("synthese.pdf").pages))
