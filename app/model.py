import locale
import textwrap

from transformers import AutoTokenizer, pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate

class Model: 

    def __init__(self):
        self.generator = None
        self.embedding = None
        self.vectorstore = None
        self.retriever = None

    def setup(self):
        self.generator_setup()
        self.embedding_setup()
        self.db_setup()

    #Setting up the text generator
    def generator_setup(self): 
        print("generator_setup")
        #The modell is a quatized version of the Falcon-7b-instruct. The quantization enables us to run the model with less computation power
        '''
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        '''
        model_id = "gpt2"#"vilsonrodrigues/falcon-7b-instruct-sharded"
        '''
        model_4bit = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            quantization_config=quantization_config,
            )'''

        tokenizer = AutoTokenizer.from_pretrained(model_id)# model_4bit
        
        # defining the pipeline
        text_generation_pipline = pipeline(
            "text-generation",
            model= model_id, ##model_4bit,
            tokenizer=tokenizer,
            use_cache=True,
            device_map="auto",
            do_sample=True,
            top_k=10,
            max_new_tokens=650,
            num_return_sequences=1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        # Integrate with Langchain: 
        def getpreferredencoding(do_setlocale = True): return "UTF-8"
        locale.getpreferredencoding = getpreferredencoding
        
        llm = HuggingFacePipeline(
            pipeline= text_generation_pipline,
            model_kwargs={"temperature": 0.2},
        )
        
        self.generator = llm
        print("generator is ready to use")
    
    #Setting up the embedding Model
    def embedding_setup(self):
        # Define the path to the pre-trained model you want to use
        modelPath = "sentence-transformers/all-MiniLM-l6-v2"

        # Create a dictionary with model configuration options, specifying to use the CPU for computations
        model_kwargs = {'device':'cpu'}

        # Create a dictionary with encoding options, specifically setting 'normalize_embeddings' to False
        encode_kwargs = {'normalize_embeddings': False}

        # Initialize an instance of HuggingFaceEmbeddings with the specified parameters
        embeddings = HuggingFaceEmbeddings(
            model_name=modelPath,     # Provide the pre-trained model's path
            model_kwargs=model_kwargs, # Pass the model configuration options
            encode_kwargs=encode_kwargs # Pass the encoding options
        )
        self.embedding=embeddings

    #Setting up the vector db
    def db_setup(self):
        print("Embeddings are being added-----")
        docs = self.TextLoader()
        db = FAISS.from_documents(docs, self.embedding)
        self.db_vectorstore = db

        retriever = db.as_retriever(search_kwargs={"k": 1})
        self.retriever = retriever


    # Loading and processing the document/information
    def TextLoader(self):
        print("Text is being loaded-----")
        loader = TextLoader('int_text_2.txt')
        documents = loader.load()
        text=str(documents[0])
        
        # Split the input text into lines based on newline characters
        lines = text.split('\n')

         # Wrap each line individually
        wrapped_lines = [textwrap.fill(line, width=110) for line in lines]

         # Join the wrapped lines back together using newline characters
        wrapped_text = '\n'.join(wrapped_lines)
        
        print("-- rapped text --" + wrapped_text)
        
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        docs = text_splitter.split_documents(documents)
        
        #to test - can be deleted: 
        print(len(docs))
        print(docs[0])
        return docs

    # Definin the QA-Prompt and running the chain
    def answer(self, question="What is the SAP BTP"):
        #Prompt Template, that receives the question and the retrieved context as input
        prompt = PromptTemplate(
            input_variables=["question","context"],
            template="""
            You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question.
            If you don't know the answer, just say that you don't know.
            Context: {context}
            Question: {question}
            Answer:
            """
        )
        
        #define the chain
        chain = prompt | self.generator

        context = self.retriever.get_relevant_documents(question)
        print("vor dem chain.invoke ----")

        #run the chain
        return{"context": context, "response": chain.invoke({"question": question, "context": context})}
        