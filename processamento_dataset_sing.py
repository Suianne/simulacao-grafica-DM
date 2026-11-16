import simulacaoDM as DM

# Processamento dos modos únicos

# Z4
modo = 4

for i in range(201):
    passo = 1 - (i*0.01)
    CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
    DM.guardar_imagens(CAMINHO, modo, passo)
    
# Z5
modo = 5

for i in range(201):
    passo = 1 - (i*0.01)
    CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
    DM.guardar_imagens(CAMINHO, modo, passo)

# Z6 
# modo = 6

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)

# # Z7
# modo = 7

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# # Z8
# modo = 8

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# # Z9
# modo = 9

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# # Z10
# modo = 10

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# # Z11
# modo = 11

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# # Z12
# modo = 12

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# # Z13
# modo = 13

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# # Z14
# modo = 14

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# # Z15
# modo = 15

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/modos_unicos/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)
    
# ZAll
# modo = 'All'

# for i in range(201):
#     passo = 1 - (i*0.01)
#     CAMINHO = f"datasetDM/Z{modo}/Z{modo}_amp{passo:.2f}.csv"
#     DM.guardar_imagens(CAMINHO, modo, passo)