########################################################################################################################################################################
# Carregamento do dataset RAF-DB, processamento das anotações e integração com PyTorch. Inclui a separação estratificada dos conjuntos de treinamento e validação
########################################################################################################################################################################

# Import que disponibiliza funções matemáticas, utilizado aqui para verificar se os votos são valores finitos
import math
# Importa o módulo random do Python, utilizado para embaralhar as amostras de treinamento e validação para a divisão estratificada de forma reproduzível
import random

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

# Classe principal do dataset RAF-DB compatível com PyTorch, permitindo carregar imagens e rótulos para treinamento, validação e teste do modelo de reconhecimento facial
########################################################################################################################################################################
class RAFDBDataset(Dataset):
    # Define as 7 emoções básicas utilizadas pelo projeto no dataset RAF-DB
    BASIC_CLASSES = [
        "Surprise",
        "Fear",
        "Disgust",
        "Happiness",
        "Sadness",
        "Anger",
        "Neutral",
    ]

    # Construtor da classe, responsável por inicializar o dataset e processar as anotações dos labels, preparando os dados para serem utilizados no treinamento
    ####################################################################################################################################################################
    def __init__(
        self,
        root_dir,
        validation_size = None, # repartição do conjunto de treino que será reservado para validação (pois o dataset não possui um conjunto próprio para esse fim)
        random_state = None, # utilizado para embaralhar as imagens, por classe, do conjunto de treino, para utilizar para o conjunto de validação
        dataset="rafdb_basic",
        split="train",
        transform=None
    ):
        # Normaliza os nomes (para evitar erros por conta de diferenças entre nomes minúsculo/maiúsculo)
        self.dataset = dataset.lower()
        self.split = split.lower()
        # Os parâmetros de divisão são necessários apenas para treino e validação
        if self.split in {"train", "valid"}:

            # Verifica se validation_size é numérico e está entre 0 e 1
            if (
                not isinstance(validation_size, (int, float))
                or isinstance(validation_size, bool)
                or not math.isfinite(validation_size)
                or not 0 < validation_size < 1
            ):
                raise ValueError(
                    "validation_size deve ser um número entre 0 e 1."
                )

            # Verifica se random_state é um inteiro válido
            if (
                not isinstance(random_state, int)
                or isinstance(random_state, bool)
            ):
                raise TypeError(
                    "random_state deve ser um inteiro."
                )

            self.validation_size = float(validation_size)
            self.random_state = random_state

        else:
            # O conjunto oficial de teste não utiliza divisão estratificada
            self.validation_size = None
            self.random_state = None

        # Converte o caminho recebido em um objeto Path. Isso permite montar caminhos sem precisar concatenar strings manualmente
        self.root_dir = Path(root_dir)
        # Salva o caminho efetivo da pasta do dataset: fer_experiment\datasets\RAFDB_Basic\
        self.dataset_dir = self.root_dir / "RAFDB_Basic"
        # Monta o caminho do arquivo de anotações (labels das imagens): fer_experiment\datasets\RAFDB_Basic\EmoLabel\list_patition_label.txt
        self.annotation_file = (
            self.dataset_dir
            / "EmoLabel"
            / "list_patition_label.txt"
        )
        # Monta o caminho da pasta onde se localizam as imagens: fer_experiment\datasets\RAFDB_Basic\Image\aligned\
        self.image_dir = (
            self.dataset_dir
            / "Image"
            / "aligned"
        )

        # Verificação da existência dos diretórios e do arquivo de anotações
        if not self.dataset_dir.is_dir():                                
            raise FileNotFoundError(                                     
                f"Diretório do RAF-DB Basic não encontrado: {self.dataset_dir}"                                    
            )                                                            
        if not self.annotation_file.is_file():                           
            raise FileNotFoundError(                                     
                f"Arquivo de anotações não encontrado: {self.annotation_file}"                                
            )                                                            
        if not self.image_dir.is_dir():                                  
            raise FileNotFoundError(                                     
                f"Diretório de imagens alinhadas não encontrado: {self.image_dir}"                                      
            )

        # Faz uma cópia da lista de classes de emoções definidas, para evitar trabalhar diretamente sobre o set original
        self.classes = self.BASIC_CLASSES.copy()
        # Define a quantidade de classes de emoções do set definido
        self.num_classes = len(self.classes)

        # Aplica uma transformação na imagem (se for fornecida). Caso contrário, a imagem PIL apenas será convertida em um tensor PyTorch
        self.transform = (
            transform if transform is not None
            else transforms.ToTensor()
        )

        # Carrega as anotações e seleciona a divisão solicitada
        self.samples = self._load_annotations()
        self.samples = self._select_split(self.samples)
        # Contagem de amostras por classe na divisão selecionada
        self.class_counts = self._count_classes(self.samples)

    # Método para carregar as anotaçõe, processando os rótulos e verificando a consistência dos dados
    ####################################################################################################################################################################
    def _load_annotations(self):
        # Armazena as amostras válidas que serão disponibilizadas ao treinamento
        samples = []
        # Armazena os nomes das imagens já processadas, para evitar duplicatas
        seen_images = set()

        # O arquivo é aberto em modo de leitura, e codificação utf-8
        with self.annotation_file.open("r", encoding="utf-8") as file:
            # Percorre os registros do .txt, linha por linha, a partir da primeira
            for line_number, line in enumerate(file, start=1):
                # Limpa os espaços em branco no início e no final da linha, para evitar erros de processamento
                line = line.strip()
                # Se a linha estiver vazia, ela é ignorada e o loop continua para a próxima linha
                if not line:
                    continue

                # Verifica se a linha possui anotações inválidas ou duplicatas
                parts = line.split()
                if len(parts) != 2:
                    raise ValueError(
                        f"Anotação inválida na linha {line_number}: "
                        f"{line!r}"
                    )
                image_name, label = parts

                if image_name in seen_images:
                    raise ValueError(
                        f"Imagem duplicada nas anotações: {image_name}"
                    )

                # Contabiliza a imagem analisada
                seen_images.add(image_name)

                # Identifica se a partição: se imagem pertence ao treino ou teste oficial
                if image_name.startswith("train_"):
                    official_split = "train"
                elif image_name.startswith("test_"):
                    official_split = "test"
                else:
                    raise ValueError(
                        f"Não foi possível identificar a divisão oficial da imagem: {image_name}"
                    )

                # Verificações de rótulo da imagem, garantindo que seja um número válido, inteiro e dentro do intervalo esperado
                try:
                    original_label = int(label)
                except ValueError as error:
                    raise ValueError(
                        f"Rótulo inválido na linha {line_number}: {label}"
                    ) from error

                if not 1 <= original_label <= self.num_classes:
                    raise ValueError(
                        f"Rótulo fora do intervalo esperado na linha "
                        f"{line_number}: {original_label}"
                    )

                # Constrói o caminho correspondente da imagem alinhada, adicionando o sufixo _aligned, correspondente às imagens originais
                image_path = Path(image_name)
                aligned_name = (
                    f"{image_path.stem}_aligned{image_path.suffix}"
                )
                image_path = self.image_dir / aligned_name
                
                # Verificação para que o carregador não aceite uma anotação cuja imagem correspondente esteja ausente
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Imagem não encontrada: {image_path}"
                    )
                
                # Adiciona a imagem válida à lista de amostras, ajustando o rótulo para ser zero-indexado (subtraindo 1 do rótulo original)
                samples.append({
                        "image_path": image_path,
                        "target": original_label - 1,
                        "sample_id": image_name,
                        "original_label": original_label,
                        "official_split": official_split,
                })
        
        # Caso nenhuma amostra válida seja encontrada, indica que o dataset não possui anotações válidas
        if not samples:
            raise ValueError(
                "Nenhuma anotação válida foi encontrada no RAF-DB Basic."
            )

        return samples

    # Divide as amostras oficiais de treinamento em treino e validação. A divisão é estratificada por classe e reproduzível por meio de uma semente aleatória local
    ####################################################################################################################################################################
    def _stratified_split(self, samples):
        # Cria um gerador aleatório local, independente do gerador global do Python
        rng = random.Random(self.random_state)

        # Separa temporariamente as amostras de acordo com seus rótulos (para dividi-las estratificadamente, em vez de embaralhar todas as imagens indiscriminadamente)
        samples_by_class = defaultdict(list)
        for sample in samples:
            samples_by_class[sample["target"]].append(sample)

        # Listas que receberão as amostras de cada classe após a divisão
        train_samples = []
        valid_samples = []

        # Laço que percorre cada classe, embaralha suas amostras e divide entre treino e validação, garantindo que a proporção de cada classe seja mantida
        for class_idx, class_samples in samples_by_class.items():
            # Verificação de tipagem e quantidade mínima (para uma classe participar da divisão treino-validação, é necessário possuir pelo menos 2 imagens)
            if self.validation_size is None or self.random_state is None:
                raise RuntimeError(
                    "A divisão estratificada exige validation_size e random_state."
                )
            if len(class_samples) < 2:
                raise ValueError(
                    f"A classe {self.classes[class_idx]} possui menos "
                    f"de duas amostras. Não é possível separá-la entre "
                    f"treino e validação."
                )

            # Então, o embaralhamento é feito dentro de cada classe, antes da seleção da validação (independente da ordem das imagens no arquivo de anotações)
            class_samples = class_samples.copy()
            rng.shuffle(class_samples)
            # Calcula a quantidade de imagens a ser reservada para validação: quantidade_de_imagens x proporção de imagens de treino reservada para validação
            valid_count = round(
                len(class_samples) * self.validation_size
            ) # Obs.: por conta do arredondamento round(), a proporção final pode não ser exatamente 15%

            # Garante que, após a divisão, a validação receba pelo menos uma amostra e o treino mantenha pelo menos uma amostra
            valid_count = max(
                1,
                min(valid_count, len(class_samples) - 1),
            )

            # Depois do embaralhamento, as primeiras amostras são destinadas à validação e as restantes ao treino
            valid_samples.extend(class_samples[:valid_count])
            train_samples.extend(class_samples[valid_count:])

        # Embaralha as divisões finais, mantendo a reprodutibilidade.
        rng.shuffle(train_samples)
        rng.shuffle(valid_samples)

        return train_samples, valid_samples

    # Método que seleciona quais amostras serão efetivamente disponibilizadas ao PyTorch: treino, validação ou teste
    ####################################################################################################################################################################
    def _select_split(self, samples):
        # Aqui, as amostras são separadas conforme a partição oficial do RAF-DB
        official_train = [
            sample
            for sample in samples
            if sample["official_split"] == "train"
        ]
        official_test = [
            sample
            for sample in samples
            if sample["official_split"] == "test"
        ]

        # Verifica se ambas partições existem e estão disponíveis para o treinamento
        if not official_train:
            raise ValueError(
                "Nenhuma amostra do treinamento oficial foi encontrada."
            )
        if not official_test:
            raise ValueError(
                "Nenhuma amostra do teste oficial foi encontrada."
            )

        # O conjunto oficial de teste é devolvido diretamente, sem participar da divisão estratificada
        if self.split == "test":
            return official_test

        # Já o conjunto de treino é dividido estratificadamente em treino e validação, produzindo os dois conjuntos a partir do conjunto oficial
        train_samples, valid_samples = self._stratified_split(
            official_train
        )
        if self.split == "train":
            return train_samples

        return valid_samples

    # Método que retorna a quantidade de amostras de cada classe
    ####################################################################################################################################################################
    def _count_classes(self, samples):
        counts = Counter(
            sample["target"] for sample in samples
        )
        # Garantindo que todas as sete classes apareçam no resumo, mesmo quando uma delas tiver 0 amostras
        return {
            class_name: counts.get(class_idx, 0)
            for class_idx, class_name in enumerate(self.classes)
        }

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

        #  Converte o rótulo categórico em um tensor inteiro, compatível com a CrossEntropyLoss
        target = torch.tensor(
            sample["target"],
            dtype=torch.long,
        )

        return {
            "image": image,
            "target": target,
            "sample_id": sample["sample_id"],
        }

    # Retorna as informações sobre a divisão carregada do dataset
    ####################################################################################################################################################################
    def get_summary(self):
        return {
            "dataset": self.dataset,
            "split": self.split,
            "num_samples": len(self.samples),
            "num_classes": self.num_classes,
            "class_counts": self.class_counts,
            "validation_size": self.validation_size,
            "random_state": self.random_state,
        }