from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Si tu as un modèle scikit-learn enregistré (model.pkl), décommente et ajuste le chemin :
MODEL_PATH = "model.pkl"
model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Récupération des champs du formulaire
    age = request.form.get("age", type=int)
    situation = request.form.get("situation")        # string
    enfants = request.form.get("enfants", type=int)
    emploi = request.form.get("emploi")              # string
    anciennete = request.form.get("anciennete", type=int)
    revenu = request.form.get("revenu", type=float)
    montant = request.form.get("montant", type=float)
    duree = request.form.get("duree", type=int)
    type_pret = request.form.get("type_pret")

    # ---> Prétraitement simple (exemple)
    # Ici il faut mettre le même prétraitement que celui utilisé pour entraîner ton modèle.
    # Cet exemple utilise une règle simple si tu n'as pas de modèle :
    if model is None:
        # Règle naïve : si ratio (montant / (revenu * duree_mois)) < threshold => accepté
        if revenu and montant and duree:
            mensualite_estimee = montant / duree
            taux_endettement = mensualite_estimee / revenu
            prob_accept = max(0.0, 1.0 - taux_endettement)  # simpliste
            accepted = prob_accept > 0.35
        else:
            prob_accept = 0.0
            accepted = False
    else:
        # Exemple de conversion en features vector — ADAPTE à ton modèle
        # features = np.array([[age, enfants, anciennete, revenu, montant, duree, ...]])
        # pred_proba = model.predict_proba(features)[0][1]
        # accepted = pred_proba >= 0.5
        # prob_accept = float(pred_proba)
        features = np.array([[age or 0, enfants or 0, anciennete or 0, revenu or 0.0, montant or 0.0, duree or 0]])
        try:
            prob_accept = float(model.predict_proba(features)[0][1])
            accepted = prob_accept >= 0.5
        except Exception:
            prob_accept = 0.0
            accepted = False

    # Formattage pour affichage
    prob_percent = round(prob_accept * 100, 2)

    return render_template("result.html",
                           accepted=accepted,
                           prob_percent=prob_percent,
                           age=age,
                           revenu=revenu,
                           montant=montant,
                           duree=duree,
                           type_pret=type_pret)

if __name__ == "__main__":
    app.run(debug=True)
