#新0804data - Neo4j  關鍵字擷取 + 向量
from neo4j import GraphDatabase                                     
import google.generativeai as genai                                  
from langchain_core.prompts import PromptTemplate                  
from langchain.chat_models import init_chat_model                    
from langgraph.graph import START, StateGraph                          
from pydantic import BaseModel                                        
from typing import List, TypedDict, Optional, Dict, Any             
import os                                                              
from dotenv import load_dotenv
import json
import re
import requests
import traceback

# 載入 .env 檔案內容
load_dotenv()

# 從環境變數中取得金鑰
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://172.29.96.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j0804")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "nuu-data-0804")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

# 初始化 Gemini 模型
genai.configure(api_key=GOOGLE_API_KEY)
llm = init_chat_model(model="gemini-2.0-flash", model_provider="google_genai")

# 定義 Prompt 模板
prompt = PromptTemplate.from_template("""# {title}
## System
{system}
## Retrieval Context
{context}
## Task
{task}
## Question
{question}
## Answer
""")

# 定義資料結構
class KeywordSearch(BaseModel):
    keywords: List[str]

class SearchResults(BaseModel):
    id: str
    summary: str
    score: float
    search_type: str
    additional_info: Optional[str] = None

class State(TypedDict):
    title: str
    system: str
    task: str
    question: str                    # 原始使用者問題（中文）
    original_question: str           # 保存最原始問題
    refined_question: str            # 意圖推理後的精煉問題
    intent_analysis: dict           # 意圖推理分析結果
    keywords: List[str]             # 提取的關鍵字
    translated_query: str           # 翻譯後的英文查詢
    search_results: List[SearchResults]  # 搜尋結果
    context: str                    # 整理後的上下文
    answer: str                     # 最終回答


# Mistral API 調用函數
def call_mistral(prompt):
    url = "https://api.mistral.ai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "mistral-small-latest",
        "temperature": 0.1,
        "top_p": 1,
        "max_tokens": 7800,
        "messages": [{"role": "user", "content": prompt}]
    }
    response = requests.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        raise Exception(f"Mistral API 錯誤：{response.status_code}, {response.text}")
    return response.json()

# 意圖推理 - 使用 Mistral 分析並澄清用戶問題意圖
def infer_intent(state: State):
    original_question = state["question"]
    
    print(f"🧠 開始意圖推理: {original_question}")
    
    try:
        # 構建意圖推理提示詞
        intent_prompt = f"""你是一個智能問題分析助手，專門分析用戶在大學資訊系統中的查詢意圖。

        用戶問題：「{original_question}」

        請分析這個問題並以 JSON 格式回答：

        {{
        "問題類型": "查詢類/諮詢類/比較類/其他",
        "核心意圖": "用戶真正想要的核心需求",
        "關鍵實體": ["涉及的系所", "部門", "服務", "人員等"],
        "時空限制": ["時間限制", "地點限制", "條件限制等"],
        "澄清問題": ["可能的明確解釋1", "可能的明確解釋2"],
        "建議關鍵字": ["最重要的關鍵字1", "關鍵字2", "關鍵字3"],
        "檢索策略": "需要的資訊類型（聯絡方式/地址/政策文件等）",
        "最佳查詢": "重新表述的明確問題"
        }}

        請確保回傳有效的 JSON 格式。"""

        # 調用 Mistral 進行意圖推理
        response = call_mistral(intent_prompt)
        intent_result = response["choices"][0]["message"]["content"].strip()
        
        # 清理 JSON 格式
        if intent_result.startswith('```json'):
            intent_result = intent_result.replace('```json', '').replace('```', '').strip()
        elif intent_result.startswith('```'):
            intent_result = intent_result.replace('```', '').strip()
        
        # 嘗試解析 JSON 回應
        try:
            intent_analysis = json.loads(intent_result)
            
            print(f"✅ 意圖推理完成:")
            print(f"   📋 問題類型: {intent_analysis.get('問題類型', 'N/A')}")
            print(f"   🎯 核心意圖: {intent_analysis.get('核心意圖', 'N/A')}")
            print(f"   🏷️  關鍵實體: {intent_analysis.get('關鍵實體', [])}")
            print(f"   ⏰ 時空限制: {intent_analysis.get('時空限制', [])}")
            print(f"   🔑 建議關鍵字: {intent_analysis.get('建議關鍵字', [])}")
            print(f"   🔍 檢索策略: {intent_analysis.get('檢索策略', 'N/A')}")
            print(f"   📝 最佳查詢: {intent_analysis.get('最佳查詢', 'N/A')}")
            
            # 更新問題為最佳查詢版本（如果有）
            best_query = intent_analysis.get('最佳查詢', '')
            if best_query and best_query.strip() and best_query != original_question:
                refined_question = best_query.strip()
                print(f"📝 問題重新表述: {original_question} → {refined_question}")
            else:
                refined_question = original_question
            
            return {
                "question": refined_question,
                "original_question": original_question,
                "intent_analysis": intent_analysis,
                "refined_question": refined_question
            }
            
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON解析失敗，使用原始問題: {e}")
            print(f"原始回應: {intent_result}")
            return {
                "question": original_question,
                "original_question": original_question,
                "intent_analysis": {},
                "refined_question": original_question
            }
            
    except Exception as e:
        print(f"❌ 意圖推理失敗: {e}")
        traceback.print_exc()
        return {
            "question": original_question,
            "original_question": original_question,
            "intent_analysis": {},
            "refined_question": original_question
        }

# 增強的關鍵字分析 - 整合意圖推理結果
def analyze_keywords(state: State):
    question = state["question"]
    intent_analysis = state.get("intent_analysis", {})
    
    try:
        # 優先使用意圖推理的建議關鍵字
        suggested_keywords = intent_analysis.get("建議關鍵字", [])
        key_entities = intent_analysis.get("關鍵實體", [])
        
        if suggested_keywords or key_entities:
            # 結合建議關鍵字和關鍵實體
            combined_suggested = suggested_keywords + key_entities
            keywords = [kw.strip() for kw in combined_suggested if len(kw.strip()) > 1]
            # 去重但保持順序
            keywords = list(dict.fromkeys(keywords))
            print(f"💡 使用意圖推理建議的關鍵字: {keywords}")
        else:
            # 後備：使用原有的 LLM 擷取關鍵字
            prompt_text = f"""請從使用者的問題中擷取有意義的關鍵詞：
            - 優先保留完整詞組，例如科系名稱「資訊工程」、機構名、地點、活動名稱等。
            - 若遇到人名，請只擷取純人名，不要包含職稱或身份稱呼詞（例如：老師、教授、學生、助教、博士、先生、小姐等）。
            - 其餘關鍵詞可兩字為一單位。
            - 排除虛詞（如「的」、「了」、「是」等）。
            - 請回傳一個 JSON 格式，包含 keywords 陣列。

            使用者問題：{question}

            請以以下格式回傳：
            {{"keywords": ["關鍵詞1", "關鍵詞2", ...]}}"""

            response = search_manager.structured_llm.generate_content(prompt_text)
            response_text = response.text.strip()
            
            # 解析 JSON 回應
            try:
                if response_text.startswith('```json'):
                    response_text = response_text.replace('```json', '').replace('```', '').strip()
                elif response_text.startswith('```'):
                    response_text = response_text.replace('```', '').strip()
                
                parsed_response = json.loads(response_text)
                keywords = [kw.strip() for kw in parsed_response.get('keywords', []) if len(kw.strip()) > 1]
                print(f"📝 LLM擷取關鍵字: {keywords}")
                
            except json.JSONDecodeError:
                # 回退到簡單關鍵字提取
                print("⚠️ JSON 解析失敗，使用簡單關鍵字提取")
                cleaned_query = re.sub(r'[^\u4e00-\u9fff\w\s]', ' ', question)
                keywords = [kw.strip() for kw in cleaned_query.split() if kw.strip()]
        
        print(f"🤖 最終提取關鍵字：{keywords}")
        return {"keywords": keywords}
        
    except Exception as e:
        print(f"❌ 關鍵字分析錯誤：{e}")
        return {"keywords": []}

#翻譯管理器 - 支援外部翻譯檔案
class TranslationManager:
    
    def __init__(self, translation_file_path=r"/root/weaviate_test/translation_mapping.json"):
        self.translation_file = translation_file_path
        self.translation_dict = self._load_translation_dict()
    
    # 載入翻譯映射檔案
    def _load_translation_dict(self) -> dict:
        try:
            with open(self.translation_file, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
            print(f"✅ 成功載入翻譯映射檔案，條目數：{len(mapping)}")
            return mapping
        except FileNotFoundError:
            print(f"⚠️ 找不到翻譯映射檔案：{self.translation_file}")
            return {}
        except Exception as e:
            print(f"❌ 載入翻譯映射失敗: {e}")
            return {}
    
    # 使用映射檔案進行翻譯，未命中則使用Mistral
    def translate_with_mapping(self, text: str) -> str:
        # 先檢查映射檔案
        direct_translation = self.translation_dict.get(text)
        if direct_translation:
            print(f"📄 映射檔案翻譯: {text} → {direct_translation}")
            return direct_translation
        
        # 檢查是否包含映射中的詞語
        translated_parts = []
        remaining_text = text
        
        for chinese_term, english_term in self.translation_dict.items():
            if chinese_term in remaining_text:
                remaining_text = remaining_text.replace(chinese_term, f"__TRANSLATED_{len(translated_parts)}__")
                translated_parts.append((chinese_term, english_term))
        
        if translated_parts:
            # 部分命中，組合翻譯
            final_translation = remaining_text
            for i, (chinese_term, english_term) in enumerate(translated_parts):
                final_translation = final_translation.replace(f"__TRANSLATED_{i}__", english_term)
            
            # 如果還有剩餘中文，用Mistral翻譯
            if self._is_chinese(final_translation):
                final_translation = self._mistral_translate(final_translation)
            
            print(f"🔄 混合翻譯: {text} → {final_translation}")
            return final_translation
        
        # 完全未命中，使用Mistral
        return self._mistral_translate(text)
    
    # 檢查文本是否包含中文字符
    def _is_chinese(self, text):
        chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')
        return bool(chinese_pattern.search(text))
    
    # 使用 Mistral 進行翻譯
    def _mistral_translate(self, text: str) -> str:
        try:
            prompt = f"請將以下中文翻譯成英文，只回傳翻譯結果：{text}"
            response = call_mistral(prompt)
            translated = response["choices"][0]["message"]["content"].strip()
            print(f"🤖 Mistral翻譯: {text} → {translated}")
            return translated
        except Exception as e:
            print(f"Mistral翻譯失敗: {e}")
            return text

#Neo4j 搜尋管理器 - 兩階段搜尋策略
class Neo4jSearchManager:
    
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.database = NEO4J_DATABASE
        self.translation_manager = TranslationManager()
        self.embedding_model = genai.GenerativeModel('models/embedding-001')
        self.structured_llm = genai.GenerativeModel('gemini-2.0-flash')
    
    #關閉數據庫連接
    def close(self):
        self.driver.close()
    # 生成文本的embedding向量
    def generate_embedding(self, text: str):
        try:
            response = genai.embed_content(
                model="models/embedding-001",
                content=text,
                task_type="retrieval_query"
            )
            return response['embedding']
        except Exception as e:
            print(f"❌ 生成 embedding 錯誤: {e}")
            return None
    # 分析關鍵字對應的分類
    def analyze_categories(self, keywords: List[str]) -> List[str]:
        if not self.driver or not keywords:
            return []
        
        try:
            with self.driver.session(database=self.database) as session:
                cypher = """
                MATCH (k:Keyword)-[:BELONGS_TO]->(c:Category)
                WHERE any(kw IN $keywords WHERE 
                    toLower(k.name) CONTAINS toLower(kw) OR 
                    toLower(kw) CONTAINS toLower(k.name))
                RETURN DISTINCT c.name as category_name
                """
                
                result = session.run(cypher, keywords=keywords)
                categories = [record["category_name"] for record in result]
                
                if categories:
                    print(f"📂 找到匹配分類: {categories}")
                else:
                    print("📂 未找到匹配分類，將進行全域搜尋")
                
                return categories
                
        except Exception as e:
            print(f"❌ 分類分析錯誤: {e}")
            return []
    # ========== 階段1: 只獲取關鍵識別資訊 ==========
    
    # 階段1: 關鍵字搜尋，直接返回Article的URL
    # 階段1: 基於分類的關鍵字搜尋
    def keyword_search_ids_only(self, keywords: List[str], limit: int) -> List[str]:
        if not keywords:
            return []
        
        # 先分析關鍵字對應的分類
        categories = self.analyze_categories(keywords)
        
        urls = []
        
        if categories:
            # 有分類時，在分類內搜尋
            print(f"🔍 [分類搜尋] 在分類 {categories} 中搜尋關鍵字: {keywords}")
            cypher = """
            // 先找到分類
            MATCH (cat:Category)
            WHERE cat.name IN $categories
            
            // 在分類下找關鍵字
            MATCH (cat)<-[:BELONGS_TO]-(k:Keyword)
            WHERE any(kw IN $keywords WHERE 
                toLower(k.name) CONTAINS toLower(kw) OR 
                toLower(kw) CONTAINS toLower(k.name))
            
            // 找到相關文章
            MATCH (a:Article)-[:HAS_KEYWORD]->(k)
            WHERE a.summary IS NOT NULL 
            AND NOT (
                a.summary CONTAINS "Not Found" OR 
                a.summary CONTAINS "页面未找到" OR 
                a.summary CONTAINS "頁面未找到" OR
                a.summary CONTAINS "404"
            )
            AND size(a.summary) > 50
            AND a.url IS NOT NULL
            
            RETURN DISTINCT a.url as article_url, 
                k.name as matched_keyword,
                cat.name as category_name
            ORDER BY k.name
            LIMIT $limit
            """
            
            with self.driver.session(database=self.database) as session:
                try:
                    result = session.run(cypher, keywords=keywords, categories=categories, limit=limit)
                    records = result.data()
                    
                    for rec in records:
                        article_url = rec["article_url"]
                        if article_url and article_url not in urls:
                            urls.append(article_url)
                            print(f"🏷️ 分類 '{rec['category_name']}' 關鍵字 '{rec['matched_keyword']}' -> {article_url}")
                            
                except Exception as e:
                    print(f"❌ 分類關鍵字查詢錯誤：{e}")
        
        # 如果分類搜尋沒有結果，或沒有找到分類，執行全域搜尋
        if not urls:
            print(f"🔍 [全域搜尋] 進行全域關鍵字搜尋: {keywords}")
            urls = self._global_keyword_search(keywords, limit)
        
        print(f"✅ 關鍵字搜尋找到 {len(urls)} 個唯一的 URL")
        return urls

    # 全域關鍵字搜尋（原有的邏輯）
    def _global_keyword_search(self, keywords: List[str], limit: int) -> List[str]:
        urls = []
        
        cypher = """
        MATCH (k:Keyword)
        WHERE any(kw IN $keywords WHERE 
            toLower(k.name) = toLower(kw) OR 
            toLower(k.name) CONTAINS toLower(kw)
        )
        MATCH (a:Article)-[:HAS_KEYWORD]->(k)
        
        WHERE a.summary IS NOT NULL 
        AND NOT (
            a.summary CONTAINS "Not Found" OR 
            a.summary CONTAINS "页面未找到" OR 
            a.summary CONTAINS "頁面未找到" OR
            a.summary CONTAINS "404"
        )
        AND size(a.summary) > 50
        AND a.url IS NOT NULL
        
        RETURN DISTINCT a.url as article_url, 
            k.name as matched_keyword
        ORDER BY k.name
        LIMIT $limit
        """
        
        with self.driver.session(database=self.database) as session:
            for kw in keywords:
                try:
                    result = session.run(cypher, keywords=[kw], limit=limit)
                    records = result.data()
                    
                    for rec in records:
                        article_url = rec["article_url"]
                        if article_url and article_url not in urls:
                            urls.append(article_url)
                            print(f"🏷️ 關鍵字 '{kw}' 匹配到: {rec['matched_keyword']} -> {article_url}")
                            
                except Exception as e:
                    print(f"❌ 關鍵字查詢錯誤：{e}")
        
        return urls
    # 階段1: 向量搜尋，直接返回Article的URL和分數
    def vector_search_ids_only(self, query_embedding, limit: int) -> List[dict]:
        if not query_embedding:
            return []
            
        with self.driver.session(database=self.database) as session:
            cypher_query = """
            CALL db.index.vector.queryNodes('translation_embedding_index', $limit, $query_embedding)
            YIELD node, score
            
            WHERE node:Translation 
            AND node.id IS NOT NULL
            AND score >= 0.7
            
            // 清理URL格式
            WITH node, score,
                CASE 
                    WHEN node.id ENDS WITH '_en_merged' THEN substring(node.id, 0, size(node.id) - 10)
                    ELSE node.id
                END as clean_url
            
            RETURN DISTINCT clean_url as article_url, 
                score
            ORDER BY score DESC
            """
            
            try:
                result = session.run(cypher_query, query_embedding=query_embedding, limit=limit)
                url_scores = []
                
                for record in result:
                    article_url = record["article_url"]
                    score = record["score"]
                    if article_url:
                        url_scores.append({
                            'url': article_url,
                            'score': score
                        })
                        print(f"🧠 向量搜尋匹配: {article_url} (分數: {score:.4f})")
                
                print(f"✅ 向量搜尋找到 {len(url_scores)} 個 URL")
                return url_scores
                
            except Exception as e:
                print(f"❌ 向量搜尋錯誤：{e}")
                return []
            
    # 合併和去重URL，保留來源資訊 - 向量搜尋結果優先
    def merge_and_deduplicate_ids(self, keyword_urls: List[str], vector_url_scores: List[dict]) -> List[dict]:
        url_info = {}
        
        # 先處理向量搜尋結果（設為優先）
        for item in vector_url_scores:
            url = item['url']
            score = item['score']
            url_info[url] = {
                'url': url,
                'search_sources': ['vector'],
                'search_type': 'vector',
                'priority': 1,
                'vector_score': score  # 保存真實的向量分數
            }
        
        # 再處理關鍵字搜尋結果
        for url in keyword_urls:
            if url not in url_info:
                # 純關鍵字結果
                url_info[url] = {
                    'url': url,
                    'search_sources': ['keyword'],
                    'search_type': 'keyword',
                    'priority': 2,
                    'vector_score': 0.0
                }
            else:
                # 混合結果（向量+關鍵字都匹配）
                url_info[url]['search_sources'].append('keyword')
                url_info[url]['search_type'] = 'hybrid'
                url_info[url]['priority'] = 0  # 最高優先級
        
        # 按優先級排序並轉換為列表
        all_results = list(url_info.values())
        final_results = sorted(all_results, key=lambda x: (x['priority'], -x.get('vector_score', 0)))
        
        # 統計各類型數量
        hybrid_count = len([r for r in final_results if r['search_type'] == 'hybrid'])
        vector_count = len([r for r in final_results if r['search_type'] == 'vector'])
        keyword_count = len([r for r in final_results if r['search_type'] == 'keyword'])
        
        print(f"🔄 排序結果: 混合({hybrid_count}) > 向量({vector_count}) > 關鍵字({keyword_count})")
        
        return final_results
        
    # ========== 階段2: 根據url批次查詢完整資料 ==========
    
    # 階段2: 根據URL批次查詢完整資料（簡化版）
    def batch_query_full_content_by_urls(self, url_info_list: List[dict]) -> List[dict]:
        if not url_info_list:
            return []
        
        urls = [info['url'] for info in url_info_list]
        print(f"📝 開始批次查詢 {len(urls)} 個URL的完整資料...")
        
        full_results = []
        
        with self.driver.session(database=self.database) as session:
            try:
                # 簡化的批次查詢 - 只查詢必要資料
                batch_query = """
                UNWIND $urls AS article_url
                MATCH (a:Article {url: article_url})
                
                // 只查詢Content內容（限制數量）
                OPTIONAL MATCH (a)-[:HAS_CONTENT]->(c:Content)
                
                // 聚合結果（限制Content數量避免記憶體問題）
                WITH a, collect(DISTINCT c.text)[..3] as content_texts
                
                RETURN 
                    a.url as article_url,
                    a.title as article_title,
                    a.summary as article_summary,
                    content_texts
                """
                
                result = session.run(batch_query, urls=urls)
                raw_results = {}
                
                for record in result:
                    article_url = record["article_url"]
                    if article_url:
                        raw_results[article_url] = dict(record)
                
                # 整合搜尋來源資訊
                for info in url_info_list:
                    url = info['url']
                    if url in raw_results:
                        full_data = raw_results[url]
                        full_data.update({
                            'search_sources': info['search_sources'],
                            'search_type': info['search_type'],
                            'priority': info.get('priority', 999),  # 加上優先級
                            'score': 0.9 if info['search_type'] == 'vector' else 0.0  # 給向量搜尋適當分數
                        })
                        
                        # 處理內容和地址
                        content_texts = full_data.get('content_texts', [])
                        full_data['contents'] = [text for text in content_texts if text and text.strip()]
                        
                        # 從摘要或內容中提取地址資訊
                        summary = full_data.get('article_summary', '')
                        all_text = summary + ' ' + ' '.join(full_data['contents'])
                        full_results.append(full_data)

                        search_type = full_data.get('search_type', 'unknown')
                        score = full_data.get('score', 0.0)
                        print(f"✅ 載入 ({search_type}): {full_data.get('article_title', 'N/A')[:50]}... 分數:{score}")
                
                print(f"📊 成功載入 {len(full_results)} 筆完整資料")
                return full_results
                
            except Exception as e:
                print(f"❌ 批次查詢失敗: {e}")
                return []
        
    # ========== 主要混合搜尋函數 (保持原有設置) ==========
    
    # 兩階段混合搜尋 - Neo4j版本（使用URL）
    def hybrid_search_two_stage(self, state: State) -> dict:
        keywords = state["keywords"]
        translated_query = state["translated_query"]
        
        print("🔍 === 階段1: 搜尋相關的URL ===")
        
        # 階段1-1: 關鍵字搜尋獲取URL（保持原有設置 limit=10）
        keyword_urls = []
        if keywords:
            print("🏷️ 執行關鍵字搜尋...")
            keyword_urls = self.keyword_search_ids_only(keywords, limit=10)
        
        # 階段1-2: 向量搜尋獲取URL（保持原有設置 limit=10）
        vector_url_scores = []
        print("🧠 執行向量搜尋...")
        query_embedding = self.generate_embedding(translated_query)
        if query_embedding:
            vector_url_scores = self.vector_search_ids_only(query_embedding, limit=10)
        
        # 階段1-3: 合併和去重URL
        print("🔄 合併和去重搜尋結果...")
        merged_urls_info = self.merge_and_deduplicate_ids(keyword_urls, vector_url_scores)
        
        if not merged_urls_info:
            print("❌ 階段1沒有找到任何相關內容")
            return {"search_results": []}
        
        # 限制處理數量 - 向量搜尋結果優先（保持原有邏輯）
        vector_results = [item for item in merged_urls_info if item['search_type'] in ['vector', 'hybrid']]
        keyword_results = [item for item in merged_urls_info if item['search_type'] == 'keyword']

        # 向量搜尋全部取用，關鍵字搜尋筆（保持原有設置）
        limited_urls_info = vector_results + keyword_results
        print(f"📋 處理結果: 向量({len(vector_results)}) + 關鍵字({min(len(keyword_results), 10)}) = {len(limited_urls_info)} 筆")
        
        
        print("🔍 === 階段2: 根據URL查詢完整資料 ===")
        
        # 階段2: 根據URL批次查詢完整資料
        full_results = self.batch_query_full_content_by_urls(limited_urls_info)
        
        if not full_results:
            print("❌ 階段2沒有成功載入任何完整資料")
            return {"search_results": []}
        
        print(f"✅ 兩階段搜尋完成，最終結果：{len(full_results)} 筆")
        return {"search_results": full_results}

# 初始化搜尋管理器
search_manager = Neo4jSearchManager()

# 翻譯查詢為英文
def translate_query(state: State):
    question = state["question"]
    
    # 檢查是否為中文
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')
    if chinese_pattern.search(question):
        translated = search_manager.translation_manager.translate_with_mapping(question)
        print(f"🌐 翻譯查詢: {question} → {translated}")
        return {"translated_query": translated}
    else:
        return {"translated_query": question}

# 執行混合搜尋 - 使用兩階段策略
def hybrid_search(state: State):
    return search_manager.hybrid_search_two_stage(state)

# 建立搜尋上下文
def build_context(state: State):
    search_results = state["search_results"]
    
    context_parts = []
    
    for i, result in enumerate(search_results, 1):
        search_type = result.get('search_type', 'unknown')
        score = result.get('score', 0)
        sources = result.get('search_sources', [])
        print(f"📄 第 {i} 筆 ({search_type}搜尋 {sources}, 分數: {score:.4f})")
        
        # 建構內容摘要
        summary = result.get('article_summary', '')
        
        # 如果沒有 summary，使用 content 的前段作為摘要
        if not summary and result.get('contents'):
            content_texts = [c for c in result['contents'] if c and len(c.strip()) > 10]
            if content_texts:
                summary = content_texts[0][:300] + '...' if len(content_texts[0]) > 300 else content_texts[0]
        
        # 建構補充資訊
        additional_info_parts = []
        
        if result.get('article_title'):
            additional_info_parts.append(f"標題: {result['article_title']}")
        
        if result.get('organizations_found'):
            orgs = [org for org in result['organizations_found'] if org]
            if orgs:
                additional_info_parts.append(f"機構: {', '.join(orgs[:2])}")
        
        if result.get('departments_found'):
            depts = [dept for dept in result['departments_found'] if dept]
            if depts:
                additional_info_parts.append(f"部門: {', '.join(depts[:2])}")
        
        if result.get('article_domain'):
            additional_info_parts.append(f"網域: {result['article_domain']}")
        
        # 顯示匹配的關鍵字
        if result.get('matched_keywords'):
            matched_kws = [kw for kw in result['matched_keywords'] if kw]
            if matched_kws:
                additional_info_parts.append(f"匹配關鍵字: {', '.join(matched_kws[:3])}")
        
        # 組合內容
        if additional_info_parts:
            additional_info = " | ".join(additional_info_parts)
            context_parts.append(f"{summary}\n{additional_info}")
        else:
            context_parts.append(summary)
    
    context = "\n\n".join(filter(None, context_parts))
    return {"context": context}

# 生成最終回答
def generate_answer(state: State):
    question = state["question"]
    search_results = state["search_results"]
    original_question = state.get("original_question", question)
    intent_analysis = state.get("intent_analysis", {})
    
    # === 添加 DEBUG 輸出 - 開始 ===
    print("\n" + "="*80)
    print("🔍 DEBUG: 傳送給 LLM 的詳細資訊")
    print("="*80)
    print(f"📝 原始問題: {original_question}")
    print(f"🔄 精煉問題: {question}")
    if intent_analysis:
        print(f"🧠 問題類型: {intent_analysis.get('問題類型', 'N/A')}")
        print(f"🎯 核心意圖: {intent_analysis.get('核心意圖', 'N/A')}")
    print(f"📊 搜尋結果數量: {len(search_results)}")
    print("-"*50)
    
    for i, result in enumerate(search_results, 1):
        print(f"\n📄 【資料 {i}】")
        print(f"   🔗 文章標題: {result.get('article_title', 'N/A')}")
        print(f"   🌐 文章網址: {result.get('article_url', 'N/A')}")
        print(f"   🏷️  搜尋類型: {result.get('search_type', 'unknown')}")
        print(f"   📈 分數: {result.get('score', 0):.4f}")
        
        # 顯示匹配的關鍵字
        if result.get('matched_keywords'):
            print(f"   🎯 匹配關鍵字: {', '.join(result['matched_keywords'])}")
        
        # 顯示詳細內容 (這是關鍵!)
        contents = result.get('contents', [])
        if contents:
            print(f"   📝 內容段落數: {len(contents)}")
            for j, content in enumerate(contents[:2], 1):  # 只顯示前2段
                print(f"   📄 段落 {j}: {content[:300]}{'...' if len(content) > 300 else ''}")
        else:
            print("   ⚠️  無詳細內容")
        
        print("-"*30)
    
    print("="*80)
    print("🤖 開始生成 LLM 上下文...")
    print("="*80)
    # === 添加 DEBUG 輸出 - 結束 ===
    
    # 整理檢索內容 (原有的代碼)
    context_text = ""
    for i, result in enumerate(search_results, 1):
        search_type = result.get('search_type', 'unknown')
        score = result.get('score', 0)
        sources = result.get('search_sources', [])
        
        context_text += f"[資料 {i}] 來源: {search_type}搜尋 {sources} (分數: {score:.3f})\n"
        
        if result.get('article_title'):
            context_text += f"文章標題: {result['article_title']}\n"
        if result.get('article_url'):
            context_text += f"文章網址: {result['article_url']}\n"
        
        # 使用 article_summary 或 content 作為摘要
        summary = result.get('article_summary', '')
        if not summary and result.get('contents'):
            content_texts = [c for c in result['contents'] if c and len(c.strip()) > 10]
            if content_texts:
                summary = content_texts[0][:300] + '...' if len(content_texts[0]) > 300 else content_texts[0]
        
        context_text += f"內容摘要: {summary}\n"
        
        if result.get('organizations_found'):
            context_text += f"機構: {', '.join(result['organizations_found'][:2])}\n"
        if result.get('departments_found'):
            context_text += f"部門: {', '.join(result['departments_found'][:2])}\n"
        if result.get('matched_keywords'):
            matched_kws = [kw for kw in result['matched_keywords'] if kw]
            if matched_kws:
                context_text += f"匹配關鍵字: {', '.join(matched_kws[:3])}\n"
        
        context_text += "\n"
    
    if not context_text.strip():
        return {"answer": "抱歉，找不到相關資訊。"}
    
    # 中文回答模板 - 加入意圖分析資訊
    template = """你是國立聯合大學的智能助手，請根據以下檢索資料回答用戶問題。
    這些資料來自 Neo4j 圖譜資料庫的混合搜尋，已經過意圖推理分析和去重和資料補充，包含了完整的聯絡資訊、地址、部門等詳細資料。

    ## 用戶原始問題：
    {original_question}
    
    ## 精煉後問題：
    {refined_question}
    
    ## 檢索資料：
    {context}

    ## 回答指引：
    1. **請用中文回答用戶的問題**
    2. 優先使用分數較高的資料回答問題
    3. 如果有聯絡資訊，請提供具體的聯絡方式（電話、信箱等）
    4. 如果有地址資訊，請提供詳細的地址位置
    5. 如果有部門資訊，請說明相關的部門和職責
    6. 如果有相關內容，可以適當引用來豐富回答
    7. 如果資料不足，請誠實說明，但盡可能提供相關資訊
    8. 回答要條理清晰，重要資訊用項目符號列出
    9. 特別注意提供實用的聯絡方式和地址等用戶關心的具體資訊
    10. 如有相關網址請提供
    11. **重要：請不要在回答中加入任何資料編號引用，如 (資料1)、(資料2) 等標記**
    12. **直接使用資料內容回答問題，不需要標註資料來源編號**
    13. **回答應該自然流暢，不包含任何括號內的引用標記**
    14. **如果多個來源提到相同資訊，請合併說明，避免重複**
    15. 回答用戶的原始問題意圖，確保內容切中要點

    ## 回答："""
    
    prompt = PromptTemplate.from_template(template)
    messages = prompt.invoke({
        "original_question": original_question,
        "refined_question": question,
        "context": context_text
    })
    
    try:
        print("✨ 生成回答中...")
        response = llm.invoke(messages)
        answer = response.content.strip()
        
        # 清理回答格式
        clean_answer = answer.replace("\\u000A", "\n")
        return {"answer": clean_answer}
        
    except Exception as e:
        print(f"⚠️ 生成回答時錯誤: {e}")
        return {"answer": "抱歉，生成回答失敗。"}

# 更新建立執行圖 - 加入意圖推理
graph_builder = StateGraph(State)
graph_builder.add_sequence([
    infer_intent,          
    analyze_keywords,       
    translate_query,      
    hybrid_search,      
    build_context,        
    generate_answer       
])
graph_builder.add_edge(START, "infer_intent")
graph = graph_builder.compile()

# Neo4j RAG 問答系統入口 - 整合意圖推理
def ask_neo4j_rag(question: str) -> str:
    input_state = {
        "title": "NUU 資訊檢索問答（Neo4j + 意圖推理）",
        "system": "你是一位智慧型助理，負責回答聯合大學相關網站問題。",
        "task": "請根據資料內容回答使用者問題，盡可能詳盡並附上網址，如無資料則明確告知查無結果，重複的資訊只輸出就好。",
        "question": question,
        "original_question": question,
        "refined_question": question,
        "intent_analysis": {},
        "keywords": [],
        "translated_query": "",
        "search_results": [],
        "context": "",
        "answer": ""
    }
    
    try:
        result = graph.invoke(input_state)
        return result["answer"]
    except Exception as e:
        print(f"❌ 執行錯誤: {e}")
        traceback.print_exc()
        return "抱歉，系統發生錯誤，請稍後再試。"

# 顯示資料庫統計資訊
def get_database_stats():
    with search_manager.driver.session(database=search_manager.database) as session:
        total_nodes = session.run("MATCH (a:Article) RETURN count(a) as count").single()["count"]
        
        error_nodes = session.run("""
            MATCH (a:Article) 
            WHERE a.summary IS NOT NULL AND (
                  a.summary CONTAINS "Not Found" OR 
                  a.summary CONTAINS "页面未找到" OR 
                  a.summary CONTAINS "頁面未找到" OR
                  a.summary CONTAINS "404")
            RETURN count(a) as count
        """).single()["count"]
        
        valid_nodes = total_nodes - error_nodes
        keyword_stats = session.run("MATCH (k:Keyword) RETURN count(k) as count").single()["count"]
        content_stats = session.run("MATCH (c:Content) RETURN count(c) as count").single()["count"]
        
        print("📊 資料庫統計：")
        print(f"總文章節點數：{total_nodes}")
        print(f"404 錯誤節點：{error_nodes}")
        print(f"有效節點：{valid_nodes}")
        print(f"關鍵字節點數：{keyword_stats}")
        print(f"內容節點數：{content_stats}")
        print(f"有效比例：{valid_nodes / total_nodes * 100:.2f}%")
        
        return {
            "total": total_nodes,
            "error": error_nodes,
            "valid": valid_nodes,
            "keywords": keyword_stats,
            "content": content_stats,
            "valid_ratio": valid_nodes / total_nodes * 100
        }

# === 主程式 ===
def main():
    try:
        # 印出統計資訊
        get_database_stats()
        print()

        print("=" * 70)
        print("💬 進入互動模式，輸入問題開始搜尋（輸入 exit 或 quit 離開）")
        print("🧠 使用意圖推理增強版混合搜尋：統一資料索取流程")
        print("📋 流程：意圖推理 → 關鍵字+向量搜尋 → 去重合併 → 批次補充資料")
        print("=" * 70)

        while True:
            user_input = input("\n❓ 請輸入問題：").strip()
            if user_input.lower() in ["exit", "quit"]:
                print("👋 結束對話")
                break
            
            if not user_input:
                print("⚠️ 請輸入有效的問題")
                continue

            # 使用加入意圖推理的問答系統
            answer = ask_neo4j_rag(user_input)
            print(f"\n💡 回答：{answer}")
    
    except Exception as e:
        print(f"⚠️ 發生錯誤: {e}")
        traceback.print_exc()
        
    except KeyboardInterrupt:
        print(f"\n\n程式中斷，謝謝使用！")
    
    finally:
        search_manager.close()

if __name__ == "__main__":
    main()