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
BOX = st(fontSize=CORPS, leading=INT * 0.97, spaceAfter=3)
synthese = [
    Paragraph("<b>Ce rapport présente une version pilote de la mission proposée : construire un modèle de prévision de la santé "
              "financière des communes, le mesurer avec rigueur et le transmettre sous forme d'outil. Trois objectifs.</b>", BOX),
    Paragraph("<b>1. Aider le bureau métier à préparer la campagne du réseau d'alerte.</b> Sur 11 campagnes simulées (2015 à 2025), "
              "sur 100 communes jugées les plus à risque, 78 sont en moyenne réellement en difficulté l'année suivante, contre 46 "
              "avec un barème expert. Parmi des communes encore saines, environ 125 alertes sur 300 se confirment, contre 69.", BOX),
    Paragraph("<b>2. Donner aux conseillers une lecture claire de chaque commune.</b> Une fiche traduit chaque chiffre en langage "
              "courant, compare la commune à celles de même taille et indique les points à vérifier en priorité.", BOX),
    Paragraph("<b>3. Comparer rigoureusement les approches</b> (barème expert, modèles entraînés sur les 35 000 communes, "
              "modèles de fondation TimesFM 2.5 et Chronos-2), avec un protocole unique et sans regard sur l'avenir. Le modèle "
              "entraîné reste premier : comparer les communes entre elles apporte plus que prolonger l'histoire de chacune.",
              st(fontSize=CORPS, leading=INT * 0.97, spaceAfter=0)),
]
encadre = Table([[synthese]], colWidths=[W])
encadre.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), GL), ("LEFTPADDING", (0, 0), (-1, -1), ML),
                             ("RIGHTPADDING", (0, 0), (-1, -1), W - X2 - COL), ("TOPPADDING", (0, 0), (-1, -1), 9),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
_, H_ENC = encadre.wrap(W, H)
Y_BANDE_HAUT, Y_BANDE_BAS = H - 92, H - 153            # bande de titre, remontée
Y_COL1_HAUT = Y_BANDE_BAS - H_ENC - 18
BAS = 46


# ---------------------------------------------------------------- décor des pages
def pastille(c, n):
    c.setFillColor(G); c.circle(W / 2, 22, 9, stroke=0, fill=1)
    c.setFillColor(colors.white); c.setFont("F-B", 8.5); c.drawCentredString(W / 2, 19, str(n))


def page1(c, doc):
    c.saveState()
    c.setFillColor(G); c.setFont("F-B", 14); c.drawRightString(W - 42.9, H - 50, "Rapport pilote")
    c.setFont("F-BI", 14); c.drawRightString(W - 42.9, H - 67, "Décembre 2026")
    c.setFillColor(GD); c.setFont("F-B", 10); c.drawString(ML, H - 50, "Oscar Benhamou")
    c.setFont("F", 8); c.drawString(ML, H - 63, "Données publiques OFGL (balances comptables DGFiP)")
    c.setFillColor(G); c.rect(0, Y_BANDE_BAS, W, Y_BANDE_HAUT - Y_BANDE_BAS, stroke=0, fill=1)
    tp = Paragraph(TITRE, st(fontName="F-B", fontSize=18, leading=22, textColor=colors.white, alignment=TA_CENTER))
    _, h = tp.wrap(W - 2 * ML, 100); tp.drawOn(c, ML, (Y_BANDE_HAUT + Y_BANDE_BAS) / 2 - h / 2 - 1)
    pastille(c, 1); c.restoreState()


def page2(c, doc):
    c.saveState()
    c.setFillColor(G); c.rect(0, H - 57, W, 57, stroke=0, fill=1)
    tp = Paragraph(TITRE, st(fontName="F-B", fontSize=14, leading=17, textColor=colors.white, alignment=TA_CENTER))
    _, h = tp.wrap(W - 2 * ML, 60); tp.drawOn(c, ML, H - 57 / 2 - h / 2 - 1)
    c.setFillColor(GD); c.setFont("F-I", 6.8)
    c.drawString(ML, 30, "Oscar Benhamou, élève-ingénieur (CentraleSupélec)")
    c.drawString(ML, 22, "Rapport pilote pour le stage DGFiP, DTNum / bureau GP2A")
    c.drawString(ML, 14, "Publié sous sa seule responsabilité.")
    c.drawRightString(W - 42.9, 30, "Code, données et journal des décisions :")
    c.drawRightString(W - 42.9, 22, "github.com/oscarbenhamou/sante-fi-communes")
    pastille(c, doc.page); c.restoreState()


f_enc = Frame(0, Y_BANDE_BAS - H_ENC - 2, W, H_ENC + 2, id="enc", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
f_a = Frame(ML, BAS, COL, Y_COL1_HAUT - BAS, id="a", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
f_b = Frame(X2, BAS, COL, Y_COL1_HAUT - BAS, id="b", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
H2 = H - 57 - 22
f_c = Frame(ML, BAS, COL, H2 - BAS, id="c", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
f_d = Frame(X2, BAS, COL, H2 - BAS, id="d", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

doc = BaseDocTemplate("synthese.pdf", pagesize=A4, title="Prédire la santé financière des communes – rapport pilote",
                      author="Oscar Benhamou", leftMargin=ML, rightMargin=W - X2 - COL, topMargin=57, bottomMargin=BAS)
doc.addPageTemplates([PageTemplate("p1", [f_enc, f_a, f_b], onPage=page1),
                      PageTemplate("p2", [f_c, f_d], onPage=page2)])

s = [NextPageTemplate("p2"), encadre, FrameBreak()]

# ---------------------------------------------------------------- page 1, colonnes
s += [sec("Le réseau d'alerte des finances locales"),
      Paragraph("Chaque année, les services de la DGFiP, avec les préfectures, repèrent les collectivités dont les "
                "finances se dégradent (circulaires de 2001 et 2013). Le but est la <b>prévention</b> : examiner tôt les "
                "communes à risque pour les accompagner. Les moyens étant limités face à 35 000 communes, tout l'enjeu "
                "est de <b>bien choisir celles à examiner</b>.", P),
      sec("La question et la définition retenue"),
      Paragraph("Classer les communes selon leur risque d'être <b>en difficulté</b> l'année suivante et dans trois ans. Une commune est "
                "en difficulté quand son <b>épargne brute est négative</b> ou qu'il lui faudrait <b>plus de 12 ans d'épargne pour "
                "rembourser sa dette</b> : c'est le plafond national de référence des communes (art. 29 de la loi n° 2018-32 de "
                "programmation des finances publiques). Environ 12 % des communes sont dans ce cas chaque année.", P),
      sec("Données et méthode")]
s += puces([
    "<b>Données</b> : comptes des communes de l'OFGL 2012-2025 (budget principal), 488 000 comptes ; totaux conformes au "
    "rapport 2026 de l'OFGL.",
    "<b>Variables</b> : 16 ratios regroupés par mécanisme économique (marge, dette, rigidité des charges, dotations, trésorerie), "
    "leur évolution et le contexte.",
    "<b>Test honnête</b> : chaque année passée, le modèle n'apprend que ce qui était connu à cette date, puis ses alertes sont "
    "confrontées à la réalité.",
    "<b>Méthodes comparées</b> : situation actuelle ; barème expert par points (ce n'est pas l'outil SCORE) ; régression "
    "logistique ; LightGBM ; TimesFM 2.5 ; Chronos-2."])
s += [Spacer(1, 4),
      KeepTogether([sec("LightGBM, le modèle entraîné, est le plus performant chaque année, chocs compris"), Paragraph("Graphique 1 : sur 100 alertes, nombre de communes réellement en difficulté l'année suivante", CAP),
                    img("graphique_igf.png", COL),
                    Paragraph("<i>Source : calculs de l'auteur, données OFGL 2012-2025, validation temporelle (prévision à 1 an). "
                              "Lecture : en 2020, année du Covid, 88 des 100 communes signalées par le modèle étaient effectivement "
                              "en difficulté.</i>", SRC)])]
t1 = tableau([["Méthode", "Note globale<br/>(AUC-PR)", "Sur 100<br/>alertes", "Sur 500<br/>alertes", "Encore saines<br/>(AUC-PR)", "À 3 ans<br/>(sur 100)"],
              ["Hasard", "0,12", "12 %", "12 %", "0,08", "11 %"], ["Situation actuelle", "0,29", "30 %", "36 %", "0,14", "25 %"],
              ["Barème expert", "0,30", "46 %", "45 %", "0,15", "32 %"], ["Régression logistique", "0,38", "64 %", "61 %", "0,21", "41 %"],
              ["LightGBM", "0,42", "78 %", "70 %", "0,24", "56 %"]], [62, 39, 33, 33, 38, 32.4], gras_ligne=5)
s += [KeepTogether([Paragraph("Tableau 1 : comparaison des méthodes (moyennes sur 11 années de test, 7 à trois ans)", CAP), t1, Spacer(1, 3),
                    Paragraph("<i>Source : calculs de l'auteur. AUC-PR : qualité de tout le classement (1 = parfait). Intervalles de "
                              "confiance à 95 % (bootstrap apparié, 500 tirages) : sur 100 alertes, 78 [76 ; 81] pour LightGBM contre "
                              "46 [42 ; 48] pour le barème, soit 32 vraies difficultés de plus [29 ; 37] ; avance significative à 1 an "
                              "comme à 3 ans. Les risques annoncés sont exacts jusqu'à 30 % et un peu surestimés au-delà (4 à 11 points à "
                              "1 an) : la fiche affiche donc la fréquence réellement observée.</i>", SRC)])]

# ---------------------------------------------------------------- modèle de fondation
s += [sec("Modèle de fondation ou modèle entraîné sur toutes les communes ?"),
      Paragraph("Un modèle de fondation pré-entraîné suffit-il à prévoir une commune à partir de sa seule histoire ? <b>TimesFM 2.5</b> "
                "(Google) et Chronos-2 (Amazon) prévoient, sans entraînement, l'épargne brute et la dette de chaque commune ; le "
                "risque est la probabilité que l'épargne passe sous la dette divisée par 12. Ils sont comparés à LightGBM "
                "et à une référence naïve (dernière valeur connue) <b>sur les mêmes communes, à 4 dates par horizon</b>.", P)]
t2 = tableau([["AUC-PR, moyenne sur 4 dates", "À 1 an", "À 3 ans"],
              ["Hasard (taux de base)", "0,11", "0,11"],
              ["Situation actuelle", "0,38", "0,25"],
              ["Référence naïve", "0,37", "0,26"],
              ["TimesFM 2.5 sans entraînement", "0,42", "0,28"],
              ["Chronos-2 sans entraînement", "0,43", "0,30"],
              ["LightGBM", "0,51", "0,35"]], [137.4, 50, 50], gras_ligne=6)
s += [KeepTogether([Paragraph("Tableau 2 : modèles de fondation sans entraînement, comparés au modèle entraîné (300 communes tirées à chaque date)", CAP), t2, Spacer(1, 3),
                    Paragraph("<i>Source : calculs de l'auteur. Dates de prévision : 2018, 2020, 2022, 2024 à 1 an ; 2016 à 2022 à 3 ans. "
                              "Lecture : LightGBM est premier dans 15 des 16 comparaisons (date × modèle de fondation). Pour prévoir "
                              "le montant d'épargne brute, les modèles de fondation ne font pas mieux que la dernière valeur connue "
                              "(erreur moyenne d'environ 103 000 € à 1 an dans les trois cas).</i>", SRC)]),
      Paragraph("Les modèles de fondation captent un signal dans l'histoire de chaque commune, mais avec 8 à 14 années de "
                "comptes, l'information utile est surtout <b>transversale</b> : comparer les communes entre elles. Ajouter les "
                "prévisions de TimesFM comme variables de LightGBM (modèle hybride) n'apporte aucun gain.", P)]

# ---------------------------------------------------------------- utiliser l'outil
s += [sec("Utiliser l'outil : deux publics, deux questions"),
      Paragraph("Pour le bureau métier : préparer la campagne du réseau d'alerte.", SOUS),
      KeepTogether([Paragraph("Figure 1 : l'onglet « Préparer la campagne » (mode anticipation, 300 communes)", CAP),
                    cadre(img("campagne2.png", COL - 4)), Spacer(1, 6)])]
s += puces([
    "<b>On choisit le nombre de communes</b> à examiner : l'outil annonce les vraies difficultés attendues (environ 125 sur 300, "
    "contre 69 avec un barème) et la part du problème national couverte.",
    "<b>Mode anticipation</b> : seulement des communes encore saines, pour agir avant que la difficulté se voie. Liste "
    "téléchargeable, par département et par taille."])
s += [Spacer(1, 4),
      KeepTogether([Paragraph("Pour le conseiller : comprendre une commune.", SOUS), Paragraph("Figure 2 : la fiche commune (exemple : Lavaur, Tarn, 11 225 habitants)", CAP),
                    cadre(img("fiche_haut_lavaur.png", COL - 4)), Spacer(1, 6)])]
s += puces([
    "<b>La réponse d'abord</b> : un niveau d'alerte et un risque traduit en fréquence observée (« environ 7 communes sur 10 "
    "de profil comparable »).",
    "<b>La situation en phrases</b>, face aux communes de même taille : épargne, dette, trésorerie, <b>rigidité</b>, "
    "<b>dépendance à l'État</b>, <b>sensibilité</b> à une baisse des recettes ; puis les courbes et les <b>points à vérifier</b> "
    "(facteurs SHAP traduits en questions)."])
s += [Spacer(1, 4), KeepTogether([Paragraph("Figure 3 : les courbes de la fiche, pour la même commune", CAP),
                                  img("courbes_lavaur.png", COL), Spacer(1, 2),
      Paragraph("<i>Lecture : les frais de personnel passent de 6,0 à 8,4 M€ depuis 2012 et la dette atteint 25,9 M€ ; "
                "l'épargne brute (1,1 M€) ne couvre plus le remboursement annuel (2,5 M€) : il faudrait 23 années d'épargne "
                "pour rembourser la dette, près du double du plafond de 12 ans.</i>", SRC)])]
enc = [Paragraph("Limites de cette version pilote", st(fontName="F-B", textColor=GD, alignment=0, spaceAfter=3))] + puces([
    "L'outil ne décide pas : une alerte est un <b>signal à vérifier</b> par une analyse financière. Les scores ne doivent "
    "pas être publiés : une inscription au réseau d'alerte a des conséquences.",
    "<b>Données publiques seulement</b> : budget principal et comptes passés ; ni l'outil SCORE ni les inscriptions "
    "réelles au réseau. Définition, seuils et présentation restent à <b>valider avec le bureau GP2A</b>.",
    "À 3 ans, la prévision est un signal de vigilance ; les risques élevés sont un peu surestimés (corrigé à "
    "l'affichage). Les facteurs SHAP expliquent le modèle, pas les causes."],
    st(fontSize=CORPS - 1, leading=(CORPS - 1) * 1.35, leftIndent=10, bulletIndent=1, spaceAfter=2))
e = Table([[enc]], colWidths=[COL])
e.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), GLL), ("LINEBEFORE", (0, 0), (0, -1), 2.5, OR),
                       ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                       ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
s += [Spacer(1, 6), e]

doc.build(s)
from pypdf import PdfReader
print("corps", CORPS, "pages:", len(PdfReader("synthese.pdf").pages))
