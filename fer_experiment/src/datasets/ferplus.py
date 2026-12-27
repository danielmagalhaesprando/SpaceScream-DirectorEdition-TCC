########################################################################################################################################################################
# Carregamento do dataset FER+ e processamento das anotações de votos das imagens. Além de integração com PyTorch e tratamento de duplicatas e conflitos
########################################################################################################################################################################

# Import utilizado para ler o arquivo fer2013new.csv, que contém as anotações dos rótulos das imagens
import csv
# Import que disponibiliza funções matemáticas, utilizado aqui para verificar se os votos são valores finitos
import math
# Import que fornece sys.float_info.epsilon, utilizado no processamento dos votos
import sys

# Importa Counter para contar ocorrências de classes e rejeições, e defaultdict para criar listas para cada nome de imagem durante a leitura das anotações
from collections import Counter, defaultdict
# Import utilizado para manipular caminhos de arquivos e diretórios
from pathlib import Path

# Importa a biblioteca Pytorch, utilizada para criar os tensores que serão entregues ao modelo
import torch
# Importa a biblioteca Pillow, utilizada para abrir e manipular as imagens
from PIL import Image
# Importa a classe-base do PyTorch para criar datasets personalizados
from torch.utils.data import Dataset
# Import que fornece a transformação padrão utilizada quando nenhuma transformação é informada
from torchvision import transforms

# Classe principal do dataset FER+ compatível com PyTorch, permitindo carregar imagens e rótulos para treinamento, validação e teste de modelos de reconhecimento facial
########################################################################################################################################################################
class FERPlusDataset(Dataset):
    # Define as 8 emoções básicas utilizadas pelo projeto no dataset FER+
    EMOTION_COLUMNS = [
        "neutral",
        "happiness",
        "surprise",
        "sadness",
        "anger",
        "disgust",
        "fear",
        "contempt",
    ]
    # Contêm classes "extras", que também aparecem no CSV, mas que não são emoções e não correspondem a saídas do modelo
    # Mas representam a ambiguidade no rótulo da imagem (unknown) ou a ausência de rosto na imagem (NF), nas votações do dataset original
    EXTRA_COLUMNS = [
        "unknown",
        "nf",
    ]
    # Concatena as duas listas. Assim, a leitura dos votos mantém a ordem esperada
    ALL_VOTE_COLUMNS = EMOTION_COLUMNS + EXTRA_COLUMNS # Isso é importante para trabalhar com índices (assim, o índice 8 representa unknown, e o índice 9 representa nf)

    # Estabelece o relacionamento da nomenclatura utilizada pelo projeto com os valores encontrados no CSV e os diretórios das imagens
    SPLITS = {
        "train": {
            "usage": "Training",
            "folder": "FER2013Train",
        },
        "valid": {
            "usage": "PublicTest",
            "folder": "FER2013Valid",
        },
        "test": {
            "usage": "PrivateTest",
            "folder": "FER2013Test",
        },
    }

    # Construtor da classe, responsável por inicializar o dataset e processar as anotações do CSV, preparando os dados para serem utilizados no treinamento
    ####################################################################################################################################################################
    def __init__(
        self,
        root_dir,
        split="train",
        transform=None,
        label_mode="crossentropy",
    ):
        # Converte o caminho recebido em um objeto Path. Isso permite montar caminhos sem precisar concatenar strings manualmente
        self.root_dir = Path(root_dir)

        # Verifica se a divisão solicitada existe no mapeamento SPLITS. Isso impede que uma divisão desconhecida seja utilizada
        if split not in self.SPLITS:
            raise ValueError(
                f"Divisão inválida: {split}. Utilize uma destas opções: {list(self.SPLITS)}"
            )
        # Restringe os modos de processamento aos dois implementados no dataset
        if label_mode not in ("crossentropy", "majority"):
            raise ValueError(
                "label_mode deve ser 'crossentropy' ou 'majority'."
            )

        # Armazenamento dos parâmetros e montagem os caminhos para o CSV e para a pasta de imagens da divisão selecionada
        self.split = split
        self.label_mode = label_mode
        self.csv_path = self.root_dir / "fer2013new.csv" # O caminho do .csv é: fer_experiment/datasets/FERPlus/fer2013new.csv
        self.image_dir = ( # O caminho das pastas com os conjuntos de imagens é: fer_experiment/datasets/FERPlus/data/
            self.root_dir
            / "data"
            / self.SPLITS[split]["folder"]
        )

        # Verificação da existência da raiz, da existência do arquivo CSV e da existência do diretório de imagens
        if not self.root_dir.exists():
            raise FileNotFoundError(
                f"Diretório FER+ não encontrado: {self.root_dir}"
            )
        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"Arquivo de anotações não encontrado: {self.csv_path}"
            )
        if not self.image_dir.is_dir():
            raise FileNotFoundError(
                f"Diretório de imagens não encontrado: {self.image_dir}"
            )

        # Aplica uma transformação na imagem (se for fornecida). Caso contrário, a imagem PIL apenas será convertida em um tensor PyTorch
        self.transform = (
            transform if transform is not None
            else transforms.ToTensor() # Reorganizando as dimensões para [Canais, Altura, Largura], e convertendo os valores de pixels para o intervalo [0, 1]
        )

        # Estruturas para armazenar os dados e auditoria:
        self.samples = [] # Amostras válidas que serão disponibilizadas ao treinamento
        self.rejection_counts = Counter() # Quantidade de amostras rejeitadas por motivo
        self.class_counts = Counter() # Quantidade de amostras associadas a cada classe predominante
        self.duplicate_counts = Counter() # Quantidade de duplicatas e conflitos encontrados
        self.conflicting_sample_ids = [] # Identificadores das imagens com anotações conflitantes
        
        # Executa a leitura e o processamento das anotações, preparando o dataset durante sua inicialização, antes de o DataLoader começar a solicitar amostras
        self._load_annotations()

    # Método que processa os dez votos de uma amostra segundo o algoritmo oficial do FER+
    ####################################################################################################################################################################
    @classmethod
    def process_votes(cls, votes, mode="crossentropy"):
        # Verificações dos modos de cálculo da função de erro e da quantidade de votos
        if mode not in ("crossentropy", "majority"):
            raise ValueError(
                f"Modo de processamento inválido: {mode}"
            )
        if len(votes) != 10:
            raise ValueError(
                f"Esperados 10 votos, recebidos {len(votes)}."
            )

        # Converte todos os valores para float, permitindo que as operações matemáticas sejam realizadas de forma consistente
        emotion_raw = [float(value) for value in votes]

        # Verificações que rejeitam valores como NaN, infinito positivo e infinito negativo e votos negativos
        if any(not math.isfinite(value) for value in emotion_raw):
            raise ValueError("Os votos devem ser valores finitos.")
        if any(value < 0 for value in emotion_raw):
            raise ValueError("Os votos não podem ser negativos.")

        # Cria um vetor para representação de uma amostra desconhecida (quando os votos não permitem identificar uma emoção de maneira suficientemente confiável)
        size = len(emotion_raw)
        emotion_unknown = [0.0] * size
        emotion_unknown[-2] = 1.0

        # Remove votos isolados: qualquer categoria com menos de aproximadamente 1 voto é zerada
        for i in range(size):
            if emotion_raw[i] < 1.0 + sys.float_info.epsilon: # O acréscimo de epsilon reproduz a comparação utilizada na implementação original
                emotion_raw[i] = 0.0

        # Armazena o total de votos após a remoção dos votos isolados
        sum_list = sum(emotion_raw)
        # Vetor resultante do processamento. Inicialmente, todas as categorias possuem zero votos selecionados
        emotion = [0.0] * size

        # O comportamento da avaliação depende do modo escolhido para processamento de erros:

        # O modo Majoritário simplesmente procura a categoria que recebeu mais votos
        if mode == "majority":
            maxval = max(emotion_raw) # Guarda o maior valor nas votações da lista

            # Porém, o modo também verifica se essa categoria recebeu mais de 50% dos votos considerados
            # Se recebeu, somente ela é selecionada. Caso contrário, a amostra é classificada como unknown e descartada
            if maxval > 0.5 * sum_list:
                emotion[emotion_raw.index(maxval)] = maxval
            else:
                emotion = emotion_unknown.copy()
            # Obs.: Em caso de empate, na prática, duas categorias com o maior valor (50%) não conseguem satisfazer a condição de maioria estrita (>50%)

        # O modo CrossEntropy preserva informações sobre a distribuição dos votos
        elif mode == "crossentropy":
            sum_part = 0.0 # soma dos votos das categorias selecionadas
            count = 0 # quantidade de categorias selecionadas
            valid_emotion = True # indica se a seleção ainda pode continuar

            # Laço que seleciona as categorias com mais votos enquanto:
            while (
                sum_part < 0.75 * sum_list # a soma dos votos das categorias selecionadas seja inferior a 75% do total de votos considerados, 
                and count < 3 # menos de 3 categorias tenham sido selecionadas, 
                and valid_emotion # a seleção de categoria de emoções continuar válida (selecionar unknown ou NF)
            ):
                # O algoritmo identifica a maior quantidade de votos ainda disponível
                maxval = max(emotion_raw)
                # Busca em todas as classes de emoções do dataset
                for i in range(size):
                    # Se a classe tiver o maior valor de votos, ela é selecionada e o valor de votos é armazenado no vetor de saída
                    if emotion_raw[i] == maxval:
                        emotion[i] = maxval
                        emotion_raw[i] = 0.0 # Zera sua posição em emotion_raw, impedindo que ela seja selecionada novamente na próxima iteração

                        sum_part += emotion[i]
                        count += 1

                        # Se uma das categorias Unknown ou NF estiverem entre as vencedoras da voração, a seleção é interrompida
                        if i >= 8:
                            valid_emotion = False
                            # Se já havia uma soma de emoções válidas maior que o voto da categoria auxiliar, o voto auxiliar é removido da distribuição selecionada
                            if sum(emotion) > maxval:
                                emotion[i] = 0.0
                                count -= 1
                                break

            # Se a soma dos votos selecionados não ultrapassou 50% do total, ou se mais de três categorias foram selecionadas, a amostra é classificada como unknown
            if sum(emotion) <= 0.5 * sum_list or count > 3:
                emotion = emotion_unknown.copy()

        # Depois da seleção, os votos são normalizados em uma distribuição de probabilidades
        emotion_sum = sum(emotion)
        # Verifica se a soma é 0, indicando que a amostra não deve ser utilizada
        if emotion_sum <= 0:
            return None
        # Caso contrário, divide cada valor da votação pela soma total
        emotion = [
            float(value) / emotion_sum
            for value in emotion
        ]

        # Identifica a categoria com maior probabilidade
        predicted_class = emotion.index(max(emotion))
        # Se o índice for 8 ou 9, significa que unknown ou nf é a categoria predominante. Então a amostra não entra no conjunto de 8 emoções e é descartada
        if predicted_class >= len(cls.EMOTION_COLUMNS):
            return None
        # Então, remove as duas últimas posições, unknown e NF. Mantendo somente as 8 emoções
        emotion = emotion[:len(cls.EMOTION_COLUMNS)]

        # Renormaliza a distribuição, agora considerando somente as 8 emoções
        emotion_sum = sum(emotion) # (Essa segunda normalização é necessária porque, ao remover unknown e nf, a soma das probabilidades restantes pode ser inferior a 1)
        if emotion_sum <= 0:
            return None
        emotion = [
            float(value) / emotion_sum
            for value in emotion
        ]

        return emotion

    # Método responsável por ler os registros do fer2013new.csv referentes à divisão selecionada, e agrupar as anotações de cada imagem
    ####################################################################################################################################################################
    def _read_annotations(self):
        # Obtém o valor de usage esperado para a divisão selecionada
        expected_usage = self.SPLITS[self.split]["usage"]
        # Cria um dicionário em que cada nome de imagem terá uma lista de ocorrências
        annotations = defaultdict(list)

        # O arquivo é aberto em modo de leitura
        with self.csv_path.open(
            "r",
            encoding="utf-8-sig", # permite lidar com um eventual BOM (Byte Order Mark) no início do .csv
            newline="",
        ) as csv_file:
            # Interpreta cada linha como um dicionário, usando os nomes das colunas como chaves
            reader = csv.DictReader(csv_file)

            if reader.fieldnames is None:
                raise ValueError("O CSV não possui cabeçalho.")

            # Cria um mapeamento dos nomes normalizados para os nomes originais
            # (permitindo que o código reconheça as colunas mesmo que o .csv tenha diferenças de maiúsculas/minúsculas ou espaços extras)
            column_map = {
                name.strip().lower(): name
                for name in reader.fieldnames
                if name is not None
            }
            # Define todas as colunas obrigatórias: divisão, nome da imagem e os 10 votos
            required_columns = [
                "usage",
                "image name",
                *self.ALL_VOTE_COLUMNS,
            ]

            # Identifica colunas obrigatórias ausentes
            missing_columns = [
                column
                for column in required_columns
                if column not in column_map
            ]
            if missing_columns:
                raise ValueError(
                    "Colunas ausentes em fer2013new.csv: "
                    f"{missing_columns}"
                )

            # Percorre os registros do .csv, a partir da linha 2 (pulando a primeira linha, que contém o cabeçalho)
            for row_number, row in enumerate(reader, start=2):
                # Normaliza as chaves do registro da mesma maneira que o cabeçalho
                normalized_row = {
                    key.strip().lower(): value
                    for key, value in row.items()
                    if key is not None
                }
                # Obtém a divisão à qual a imagem pertence
                usage = (normalized_row.get("usage") or "").strip()
                # Se a divisão não corresponder àquela que está sendo carregada (seja treino, validação ou teste), a linha é ignorada
                if usage != expected_usage:
                    continue

                # Obtém o nome da imagem e remove espaços desnecessários
                image_name = (
                    normalized_row.get("image name") or ""
                ).strip()

                # Se não houver nome de imagem, o registro é ignorado e contabilizado (não é possível associar os votos a uma amostra sem nome)
                if not image_name:
                    self.rejection_counts[
                        "sem_imagem_associada"
                    ] += 1
                    continue

                try:
                    # Obtém os 10 votos na ordem definida em ALL_VOTE_COLUMNS e converte cada um para float
                    votes = tuple(
                        float(normalized_row[column])
                        for column in self.ALL_VOTE_COLUMNS
                    ) # (Obs.: as anotações originais não precisam ser alteradas depois de lidas)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Votos inválidos na linha {row_number} do CSV: {error}"
                    ) from error

                # Verificações de integridade numérica da quantidade de votos
                if any(not math.isfinite(value) for value in votes):
                    raise ValueError(
                        f"Votos não finitos na linha {row_number}."
                    )
                if any(value < 0 for value in votes):
                    raise ValueError(
                        f"Votos negativos na linha {row_number}."
                    )

                # Armazena a ocorrência no dicionário, agrupando registros pelo nome da imagem
                annotations[image_name].append(
                    (row_number, votes)
                )

        return annotations

    # Método para ler, processar votos, associar os alvos às imagens e tratar duplicatas
    ####################################################################################################################################################################
    def _load_annotations(self):
        # Obtém o dicionário de ocorrências agrupadas por imagem
        annotations = self._read_annotations()

        # Cada imagem é analisada individualmente: considerando seu nome e todas as linhas do .csv associadas a ela (ocorrências)
        for image_name, occurrences in annotations.items():
            # Verificação de duplicatas: se houver mais de uma ocorrência para o mesmo nome de imagem
            if len(occurrences) > 1:
                # Verifica se todas possuem os mesmos votos, selecionando os votos da primeira ocorrência como referência
                reference_votes = occurrences[0][1]
                # Compara os votos de todas as ocorrências seguintes com a primeira
                all_identical = all(
                    votes == reference_votes
                    for _, votes in occurrences[1:]
                )

                # Se todas as anotações forem iguais, considera apenas a primeira ocorrência, e descarta as duplicatas
                if all_identical:
                    self.duplicate_counts[
                        "duplicatas_identicas_removidas"
                    ] += len(occurrences) - 1
                    # contabilizando quantos registros extras foram removidos

                # Se as anotações forem diferentes, as imagens são descartada por completo
                else:
                    # contabilizandp a imagem conflitante e todos os registros envolvidos
                    self.duplicate_counts[
                        "imagens_com_anotacoes_conflitantes_excluidas"
                    ] += 1
                    self.duplicate_counts[
                        "registros_em_conflito_excluidos"
                    ] += len(occurrences)
                    # e armazena o identificador das imagens removidas
                    self.conflicting_sample_ids.append(image_name)

                    continue

            # No caso de duplicatas idênticas, basta utilizar a primeira ocorrência. Se não houver duplicatas, essa também será a única ocorrência
            _, votes = occurrences[0]

            # Aqui, é realizado o processamento oficial dos votos, aplicando o modo escolhido no construtor
            target = self.process_votes(
                votes,
                mode=self.label_mode,
            )
            # Se o resultado for None, a amostra é descartada e contabilizada
            if target is None:
                self.rejection_counts[
                    "rejeitada_pelo_processamento_dos_votos"
                ] += 1

                continue

            # Monta o caminho completo associado à imagem
            image_path = self.image_dir / image_name

            # Verificação se o arquivo realmente existe
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Imagem referenciada no CSV não encontrada: {image_path}"
                )

            # Armazena o caminho da imagem, o alvo processado e o identificador da amostra
            self.samples.append({
                "image_path": image_path,
                "target": target,
                "sample_id": image_name,
            })

            # Contabiliza a classe predominante e incrementa sua contagem
            # No modo majority, o alvo é one-hot, então a classe encontrada é a classe majoritária
            # No modo crossentropy, o alvo pode conter probabilidades distribuídas entre várias emoções, e a contagem representa a classe com maior probabilidade
            class_index = target.index(max(target))
            self.class_counts[
                self.EMOTION_COLUMNS[class_index]
            ] += 1

    # Método que retorna a quantidade de amostras válidas armazenada
    # Para que o PyTorch reconheça a classe como um dataset utilizável e o DataLoader possa determinar o tamanho do dataset e organizar a geração dos lotes
    ####################################################################################################################################################################
    def __len__(self):
        return len(self.samples)

    # Método que recebe o índice de uma amostra, fornecido pelo DataLoader ou por quem acessar diretamente o dataset, e recupera seus dados
    ####################################################################################################################################################################
    def __getitem__(self, index):
        sample = self.samples[index]
        # Abre a imagem usando Pillow, e transforma a imagem em três canais de cor RGB, de forma que as arquiteturas MobileNetV3 e EfficientNetV2 possam utilizá-la
        with Image.open(sample["image_path"]) as image_file:
            image = image_file.convert("RGB")

        # Aplica as transformações fornecidas pelo loaders.py (redimensionamento, normalização e possíveis transformações de data augmentation)
        image = self.transform(image) # Resultando em um tensor [Numero_de_Canais x Altura x Largura]

        # Converte a distribuição de probabilidades (no modo CrossEntropy) para float32
        if self.label_mode == "crossentropy":
            target = torch.tensor(
                sample["target"],
                dtype=torch.float32,
            )
        # No modo Majority, o alvo é transformado em um índice inteiro da classe predominante para validação/teste
        else:
            class_index = sample["target"].index(
                max(sample["target"])
            )
            target = torch.tensor(
                class_index,
                dtype=torch.long,
            )

        # Resultando em um dicionário com: o tensor da imagem, o alvo correspondente e o identificador original da imagem
        return {
            "image": image,
            "target": target,
            "sample_id": sample["sample_id"],
        }

    # Retorna as informações sobre o carregamento do dataset para auditoria
    ####################################################################################################################################################################
    def get_summary(self):
        return {
            "split": self.split,
            "label_mode": self.label_mode,
            "total_samples": len(self.samples),
            "class_counts": dict(self.class_counts),
            "rejection_counts": dict(self.rejection_counts),
            "duplicate_counts": dict(self.duplicate_counts),
            "conflicting_sample_ids": list(
                self.conflicting_sample_ids
            ),
        }
