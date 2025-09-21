#新data0804 - ContentSummaryEn0804 集合 (英文摘要) + Neo4j 關鍵字搜尋 新data0804
from typing import List, TypedDict, Dict, Optional
from langchain_core.documents.base import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langgraph.graph import START, StateGraph
import weaviate
from weaviate import connect_to_local
import weaviate.classes as wvc
import google.generativeai as genai
from neo4j import GraphDatabase
from pydantic import BaseModel
import os
import dotenv
import time
import re
import requests
import traceback
import json

# 加載環境變數
dotenv.load_dotenv()

# 設定 API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

genai.configure(api_key=GOOGLE_API_KEY)

# Setup LLM
from langchain.chat_models import init_chat_model
llm: BaseChatModel = init_chat_model(model="gemini-2.0-flash", model_provider="google_genai")

#翻譯管理器 - 支援外部翻譯檔案
class TranslationManager:
    
    def __init__(self, translation_file_path=r"/root/weaviate_test/translation_mapping.json"):
        self.translation_file = translation_file_path
        self.translation_dict = self._load_translation_dict()
    
    #直接從 self.translation_file 讀取翻譯映射檔案，不存在則報錯
    def _load_translation_dict(self) -> dict:
        try:
            with open(self.translation_file, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
            print(f"✅ 成功載入翻譯映射檔案，條目數：{len(mapping)}")
            return mapping
        except FileNotFoundError:
            raise FileNotFoundError(f"找不到翻譯映射檔案：{self.translation_file}，請先建立檔案。")
        except Exception as e:
            print(f"❌ 載入翻譯映射失敗: {e}")
            return {}
        
    #從映射檔案中獲取翻譯
    def get_translation(self, chinese_text: str) -> Optional[str]:
        return self.translation_dict.get(chinese_text)
    
    #使用映射檔案進行翻譯，未命中則使用 Mistral 進行翻譯
    def translate_with_mapping(self, text: str) -> str:
        # 先檢查映射檔案
        direct_translation = self.get_translation(text)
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
            if is_chinese(final_translation):
                final_translation = self._mistral_translate(final_translation)
            
            print(f"🔄 混合翻譯: {text} → {final_translation}")
            return final_translation
        
        # 完全未命中，使用Mistral
        return self._mistral_translate(text)
    
    # 使用 Mistral 進行翻譯
    def _mistral_translate(self, text: str) -> str:
        try:
            prompt = f"""請將以下中文翻譯成英文，只回傳翻譯結果：{text}"""
            response = call_mistral(prompt)
            translated = response["choices"][0]["message"]["content"].strip()
            print(f"🤖 Mistral翻譯: {text} → {translated}")
            return translated
        except Exception as e:
            print(f"❌ Mistral翻譯失敗: {e}")
            return text

# 檢查文本是否包含中文字符
def is_chinese(text):
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')
    return bool(chinese_pattern.search(text))

# 調用 Mistral API 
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
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }
    response = requests.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        raise Exception(f"Mistral API 錯誤：{response.status_code}, {response.text}")
    return response.json()

# 分割關鍵字函數
def split_keywords(s: str):
    return [kw.strip() for kw in re.split(r"[、,，]", s) if len(kw.strip()) > 1]

# Gemini 嵌入器
class GeminiEmbedder:
    def embed_query(self, text: str) -> List[float]:
        try:
            response = genai.embed_content(
                model="models/embedding-001",
                content=text
            )
            return response['embedding']
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return [0.0] * 768

# 關鍵字搜尋結構
class Search(BaseModel):
    keywords: List[str]


#混合RAG系統：Weaviate語義檢索 + Neo4j關鍵字檢索 + 分類分析
class HybridRAG:
    
    # 初始化連接
    def __init__(self):
        self.weaviate_client = None
        self.neo4j_driver = None
        self.embedder = None
        self.weaviate_collection = None
        
        # 初始化翻譯管理器
        self.translator = TranslationManager()
        
        # 嘗試連接 Weaviate
        try:
            self.weaviate_client = connect_to_local(
                skip_init_checks=True,
                additional_config=wvc.init.AdditionalConfig(
                    timeout=wvc.init.Timeout(init=60, query=30, insert=30)
                )
            )
            print("✅ 成功連接到 Weaviate")
            
            # 載入 Weaviate 集合
            try:
                self.weaviate_collection = self.weaviate_client.collections.get("ContentSummaryEn0804")
                self.text_field = "english_summary"
                print(f"📚 已載入 ContentSummaryEn0804 集合")
            except Exception as e:
                print(f"⚠️ 無法載入 ContentSummaryEn0804 集合: {e}")
                self.weaviate_collection = None
                
        except Exception as e:
            print(f"❌ Weaviate 連接失敗: {e}")
            self.weaviate_client = None
        
        # 嘗試連接 Neo4j
        try:
            self.neo4j_driver = GraphDatabase.driver(
                "bolt://172.29.96.1:7687",
                auth=("neo4j", "neo4j0804"),
                database="nuu-data-0804",
                max_connection_lifetime=3600,
                max_connection_pool_size=50,
                connection_acquisition_timeout=60,
                connection_timeout=20,
                resolver=None
            )
            
            # 測試連接
            with self.neo4j_driver.session() as session:
                result = session.run("RETURN 1 as test")
                result.single()
            print("✅ 成功連接到 Neo4j")
            
        except Exception as e:
            print(f"❌ Neo4j 連接失敗: {e}")
            self.neo4j_driver = None
        
        # 初始化嵌入器
        try:
            self.embedder = GeminiEmbedder()
            print("✅ 初始化 Gemini 嵌入器")
        except Exception as e:
            print(f"❌ 嵌入器初始化失敗: {e}")
            self.embedder = None
            
        
    # 基於分類的Neo4j關鍵字檢索
    def neo4j_keyword_search(self, keywords: List[str], limit: int = 10) -> List[Document]:
        if not self.neo4j_driver or not keywords:
            print("⚠️ Neo4j路徑不可用：缺少連接或關鍵字")
            return []
        
        try:
            print(f"🔍 [Neo4j關鍵字路徑] 搜尋關鍵字: {keywords}")
            return self._neo4j_global_search(keywords, limit)
            
        except Exception as e:
            print(f"❌ Neo4j 關鍵字搜尋失敗: {e}")
            return []
        
    # Neo4j 全域關鍵字搜尋
    def _neo4j_global_search(self, keywords: List[str], limit: int = 10) -> List[Document]:
        try:
            cypher = """
            MATCH (k:Keyword)
            WHERE any(kw IN $keywords WHERE 
                toLower(k.name) CONTAINS toLower(kw) OR 
                toLower(kw) CONTAINS toLower(k.name))
            
            MATCH (a:Article)-[:HAS_KEYWORD]->(k)
            OPTIONAL MATCH (a)-[:HAS_CONTENT]->(c:Content)
            OPTIONAL MATCH (k)-[:BELONGS_TO_CATEGORY]->(cat:Category)
            
            WITH DISTINCT a, c, k, cat,
                CASE 
                WHEN k.name IN $keywords THEN 1.0
                ELSE 0.8
                END as keyword_score
            
            RETURN a.url AS article_url, 
                a.title AS article_title,
                a.domain AS article_domain,
                collect(DISTINCT {
                    id: c.id, 
                    text: c.text, 
                    type: c.type, 
                    order: c.order
                }) AS contents,
                collect(DISTINCT k.name) AS keywords_found,
                collect(DISTINCT cat.name) AS categories_found,
                max(keyword_score) as match_score
            ORDER BY match_score DESC
            LIMIT $limit
            """
            
            with self.neo4j_driver.session() as session:
                result = session.run(cypher, keywords=keywords, limit=limit)
                records = result.data()
            
            print(f"✅ [全域搜尋] 找到 {len(records)} 筆結果")
            return self._convert_neo4j_to_documents(records, "Neo4j_Global")
            
        except Exception as e:
            print(f"❌ Neo4j 全域搜尋失敗: {e}")
            return []

    # 將Neo4j記錄轉換為Document格式
    def _convert_neo4j_to_documents(self, records: List[Dict], source_type: str) -> List[Document]:
        documents = []
        
        for rec in records:
            text_parts = []
            if rec.get('article_title'):
                text_parts.append(f"標題: {rec['article_title']}")
            if rec.get('article_url'):
                text_parts.append(f"網址: {rec['article_url']}")
            if rec.get('contents'):
                content_texts = []
                for content in rec['contents']:
                    if content and content.get('text'):
                        content_text = content['text']
                        content_type = content.get('type', '')
                        if content_type:
                            content_texts.append(f"[{content_type}] {content_text}")
                        else:
                            content_texts.append(content_text)
            if content_texts:
                text_parts.append(f"內容: {' '.join(content_texts)}")
            if rec.get('keywords_found'):
                text_parts.append(f"關鍵字: {', '.join(rec['keywords_found'])}")
            if rec.get('categories_found'):
                text_parts.append(f"分類: {', '.join(rec['categories_found'])}")
            if rec.get('contacts'):
                for contact in rec['contacts']:
                    if contact and contact.get('value'):
                        text_parts.append(f"聯絡方式({contact.get('type', '')}): {contact['value']} {contact.get('department', '')}")
            if rec.get('addresses'):
                for address in rec['addresses']:
                    if address and address.get('full_address'):
                        text_parts.append(f"地址: {address['full_address']} (城市: {address.get('city', '')}, 區域: {address.get('district', '')})")
            if rec.get('departments_found'):
                text_parts.append(f"部門: {', '.join(rec['departments_found'])}")
            
            content = "\n".join(text_parts)
            match_score = rec.get('match_score', 0.5)
            
            doc = Document(
                page_content=content,
                metadata={
                    'source': source_type,
                    'article_url': rec.get('article_url', ''),
                    'article_title': rec.get('article_title', ''),
                    'match_score': match_score,
                    'enhanced': True
                }
            )
            documents.append(doc)
        
        return documents
    
    # Weaviate 語義檢索路徑
    def weaviate_search(self, query: str, limit: int = 10) -> List[Document]:
        if not self.weaviate_client or not self.embedder or not self.weaviate_collection or not self.neo4j_driver:
            print("⚠️ Weaviate路徑不可用：缺少必要組件")
            return []
        
        try:
            print(f"🔍 [Weaviate路徑] 進行語義檢索...")
            query_vector = self.embedder.embed_query(query)
            weaviate_results = self._weaviate_vector_search(query_vector, limit)
            
            if not weaviate_results:
                print("❌ Weaviate 搜尋無結果")
                return []
            
            # 提取 neo4j_id 並查詢 Neo4j 獲取完整資訊
            neo4j_ids = []
            weaviate_data = {}
            
            for result in weaviate_results:
                neo4j_id = result['neo4j_id']
                if neo4j_id:
                    neo4j_ids.append(neo4j_id)
                    weaviate_data[neo4j_id] = result
            
            if not neo4j_ids:
                print("⚠️ 沒有找到有效的 neo4j_id")
                return []
            
            print(f"🔍 [Weaviate路徑] 使用 {len(neo4j_ids)} 個 ID 查詢 Neo4j...")
            enhanced_documents = self._query_neo4j_by_ids(neo4j_ids, weaviate_data, source="Weaviate+Neo4j")
            
            print(f"✅ [Weaviate路徑] 生成 {len(enhanced_documents)} 筆增強文檔")
            return enhanced_documents
            
        except Exception as e:
            print(f"❌ Weaviate 搜尋失敗: {e}")
            return []
    
    # Weaviate 向量搜尋
    def _weaviate_vector_search(self, query_vector: List[float], limit: int) -> List[dict]:
        results = []
        
        try:
            response = self.weaviate_collection.query.near_vector(
                near_vector=query_vector,
                limit=limit,
                return_metadata=wvc.query.MetadataQuery(distance=True)
            )
            
            for obj in response.objects:
                content = obj.properties.get(self.text_field, '')
                if not content or content.strip() == "":
                    continue
                
                distance = float(obj.metadata.distance) if obj.metadata.distance is not None else 1.0
                similarity = max(0, 1.0 - distance)
                
                result = {
                    'weaviate_uuid': str(obj.uuid),
                    'english_summary': content,
                    'neo4j_id': obj.properties.get('neo4j_id', ''),
                    'article_url': obj.properties.get('article_url', ''),
                    'language': obj.properties.get('language', 'en'),
                    'similarity': similarity,
                    'distance': distance
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            print(f"❌ Weaviate 向量搜尋失敗: {e}")
            return []
    
    # 根據 neo4j_id 列表查詢 Neo4j 中的完整資料
    def _query_neo4j_by_ids(self, neo4j_ids: List[str], weaviate_data: dict, source: str = "Enhanced") -> List[Document]:
        if not self.neo4j_driver or not neo4j_ids:
            return []
        
        enhanced_documents = []
        
        for neo4j_id in neo4j_ids:
            print(f"🔍 查詢 Neo4j ID: {neo4j_id}")
            start_time = time.time()
            
            try:
                # 分階段查詢策略
                content_data = self._get_content_info(neo4j_id)
                if not content_data:
                    print(f"⚠️ Content 資料不存在: {neo4j_id}")
                    continue
                
                article_data = self._get_article_info(neo4j_id)
                org_data = self._get_organization_info(neo4j_id)
                
                # 合併資料
                combined_data = {**content_data, **article_data, **org_data}
                
                # 建立增強文檔
                weaviate_info = weaviate_data.get(neo4j_id, {})
                enhanced_doc = self._create_enhanced_document_optimized(combined_data, weaviate_info)
                enhanced_documents.append(enhanced_doc)
                
                elapsed = time.time() - start_time
                print(f"✅ 查詢完成 ({elapsed:.2f}s)")
                
            except Exception as e:
                elapsed = time.time() - start_time
                print(f"❌ 查詢失敗 ({elapsed:.2f}s): {e}")
                
                # 使用 Weaviate 備案
                weaviate_info = weaviate_data.get(neo4j_id, {})
                if weaviate_info:
                    fallback_doc = Document(
                        page_content=weaviate_info.get('english_summary', ''),
                        metadata={
                            'source': 'Weaviate_fallback',
                            'neo4j_id': neo4j_id,
                            'similarity': weaviate_info.get('similarity', 0),
                            'enhanced': False
                        }
                    )
                    enhanced_documents.append(fallback_doc)
        
        return enhanced_documents
    
    # 獲取 Content 基本資訊
    def _get_content_info(self, neo4j_id: str) -> dict:
        query = """
        MATCH (content:Content {neo4j_id: $neo4j_id})
        RETURN 
            content.neo4j_id as content_neo4j_id,
            content.id as content_id,
            content.text as content_text,
            content.type as content_type,
            content.order as content_order
        """
        
        try:
            with self.neo4j_driver.session() as session:
                result = session.run(query, neo4j_id=neo4j_id)
                record = result.single()
                return dict(record) if record else {}
        except Exception as e:
            print(f"❌ Content 查詢失敗: {e}")
            return {}
        
    # 獲取 Article 資訊
    def _get_article_info(self, neo4j_id: str) -> dict:
        query = """
        MATCH (content:Content {neo4j_id: $neo4j_id})
        OPTIONAL MATCH (article:Article)-[:HAS_CONTENT]->(content)
        RETURN 
            article.neo4j_id as article_neo4j_id,
            article.url as article_url,
            article.title as article_title,
            article.domain as article_domain,
            article.og_image as article_og_image
        """
        
        try:
            with self.neo4j_driver.session() as session:
                result = session.run(query, neo4j_id=neo4j_id)
                record = result.single()
                return dict(record) if record else {}
        except Exception as e:
            print(f"❌ Article 查詢失敗: {e}")
            return {}
        
    # 獲取 Organization 資訊
    def _get_organization_info(self, neo4j_id: str) -> dict:
        query = """
        MATCH (content:Content {neo4j_id: $neo4j_id})
        OPTIONAL MATCH (article:Article)-[:HAS_CONTENT]->(content)
        OPTIONAL MATCH (article)-[:BELONGS_TO]->(org:Organization)
        RETURN 
            org.name as org_name,
            org.type as org_type,
            org.unified_number as org_unified_number
        LIMIT 1
        """
        
        try:
            with self.neo4j_driver.session() as session:
                result = session.run(query, neo4j_id=neo4j_id)
                record = result.single()
                return dict(record) if record else {}
        except Exception as e:
            print(f"❌ Organization 查詢失敗: {e}")
            return {}
        
    # 優化版增強文檔建立
    def _create_enhanced_document_optimized(self, neo4j_data: dict, weaviate_info: dict) -> Document:
        try:
            content_parts = []
            
            # Weaviate 英文摘要
            base_content = weaviate_info.get('english_summary', '')
            if base_content:
                content_parts.append(base_content)
            
            # Neo4j Content 原始文本
            content_text = neo4j_data.get('content_text')
            if content_text and content_text != base_content:
                content_parts.append(f"【原始內容】\n{content_text}")
            
            # Article 資訊
            article_title = neo4j_data.get('article_title')
            if article_title:
                content_parts.append(f"【文章標題】\n{article_title}")
                
            article_url = neo4j_data.get('article_url')
            if article_url:
                content_parts.append(f"【文章網址】\n{article_url}")
            
            # 組織資訊
            org_name = neo4j_data.get('org_name')
            if org_name:
                org_info = org_name
                org_type = neo4j_data.get('org_type')
                if org_type:
                    org_info += f" ({org_type})"
                content_parts.append(f"【所屬組織】\n{org_info}")
            
            # 組合內容
            enhanced_content = "\n\n".join(content_parts) if content_parts else "無內容"
            
            # 建立 metadata
            metadata = {
                'source': 'Weaviate+Neo4j_optimized',
                'neo4j_id': neo4j_data.get('content_neo4j_id', ''),
                'similarity': weaviate_info.get('similarity', 0),
                'enhanced': True,
                'article_title': article_title or '',
                'article_url': neo4j_data.get('article_url', ''),
                'content_type': neo4j_data.get('content_type', ''),
                'organization': org_name or ''
            }
            
            return Document(page_content=enhanced_content, metadata=metadata)
            
        except Exception as e:
            print(f"❌ 文檔建立失敗: {e}")
            # 返回基礎 Weaviate 文檔
            return Document(
                page_content=weaviate_info.get('english_summary', 'Error'),
                metadata={
                    'source': 'Error_fallback',
                    'neo4j_id': weaviate_info.get('neo4j_id', ''),
                    'enhanced': False
                }
            )
            
    # 建立增強文檔 (保留備用)
    def _create_enhanced_document(self, neo4j_record, weaviate_info: dict, source: str) -> Document:
        try:
            base_content = weaviate_info.get('english_summary', '')
            content_parts = [base_content] if base_content else []
            
            content_text = neo4j_record.get('content_text')
            if content_text and content_text != base_content:
                content_parts.append(f"【原始內容】\n{content_text}")
            
            article_title = neo4j_record.get('article_title')
            if article_title:
                content_parts.append(f"【文章標題】\n{article_title}")
            
            article_domain = neo4j_record.get('article_domain')
            if article_domain:
                content_parts.append(f"【網站來源】\n{article_domain}")
            
            # 添加聯絡資訊
            contacts = neo4j_record.get('contacts', [])
            valid_contacts = [c for c in contacts if c.get('value')]
            if valid_contacts:
                contact_lines = []
                for contact in valid_contacts:
                    contact_type = contact.get('type', '聯絡方式')
                    contact_value = contact.get('value', '')
                    contact_dept = contact.get('department', '')
                    
                    contact_line = f"{contact_type}: {contact_value}"
                    if contact_dept:
                        contact_line += f" ({contact_dept})"
                    contact_lines.append(contact_line)
                
                if contact_lines:
                    content_parts.append(f"【聯絡資訊】\n" + "\n".join(contact_lines))
            
            # 添加地址資訊
            addresses = neo4j_record.get('addresses', [])
            valid_addresses = [a for a in addresses if a.get('full_address')]
            if valid_addresses:
                address_lines = []
                for addr in valid_addresses:
                    full_addr = addr.get('full_address', '')
                    city = addr.get('city', '')
                    district = addr.get('district', '')
                    
                    addr_line = full_addr
                    if city and district:
                        addr_line += f" ({city}{district})"
                    elif city:
                        addr_line += f" ({city})"
                    
                    address_lines.append(addr_line)
                
                if address_lines:
                    content_parts.append(f"【地址資訊】\n" + "\n".join(address_lines))
            
            # 添加部門資訊
            departments = neo4j_record.get('departments', [])
            valid_departments = [d for d in departments if d.get('name')]
            if valid_departments:
                dept_lines = []
                for dept in valid_departments:
                    dept_name = dept.get('name', '')
                    dept_type = dept.get('type', '')
                    
                    dept_line = dept_name
                    if dept_type:
                        dept_line += f" ({dept_type})"
                    dept_lines.append(dept_line)
                
                if dept_lines:
                    content_parts.append(f"【所屬部門】\n" + "\n".join(dept_lines))
            
            enhanced_content = "\n\n".join(content_parts)
            
            metadata = {
                'source': source,
                'weaviate_uuid': weaviate_info.get('weaviate_uuid', ''),
                'neo4j_id': neo4j_record.get('content_neo4j_id', ''),
                'similarity': weaviate_info.get('similarity', 0),
                'distance': weaviate_info.get('distance', 1.0),
                'enhanced': True,
                'article_title': article_title or '',
                'article_url': neo4j_record.get('article_url', ''),
                'article_domain': article_domain or '',
                'contact_count': len(valid_contacts),
                'address_count': len(valid_addresses),
                'department_count': len(valid_departments),
            }
            
            return Document(page_content=enhanced_content, metadata=metadata)
            
        except Exception as e:
            print(f"❌ 建立增強文檔失敗: {e}")
            return Document(
                page_content=weaviate_info.get('english_summary', '建立文檔失敗'),
                metadata={
                    'source': f'{source}_error',
                    'neo4j_id': weaviate_info.get('neo4j_id', ''),
                    'similarity': weaviate_info.get('similarity', 0),
                    'enhanced': False
                }
            )

# RAG 系統狀態定義
class State(TypedDict):
    question: str
    original_question: str
    translated_question: str
    is_chinese_query: bool
    keywords: List[str]
    weaviate_context: List[Document]
    neo4j_context: List[Document]
    merged_context: List[Document]
    answer: str

# 初始化混合RAG系統
hybrid_rag = HybridRAG()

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

# 增強的問題處理 - 整合意圖推理結果
def enhanced_process_question(state: State):
    question = state["question"]
    intent_analysis = state.get("intent_analysis", {})
    original_question = state.get("original_question", question)
    
    # 檢查是否包含中文
    is_chinese_query = is_chinese(original_question)
    
    if is_chinese_query:
        print(f"🈶 檢測到中文查詢，準備翻譯...")
        try:
            translated_question = hybrid_rag.translator.translate_with_mapping(question)
            print(f"🔄 翻譯結果: {translated_question}")
        except Exception as e:
            print(f"⚠️ 翻譯失敗，使用原始問題: {e}")
            translated_question = question
            is_chinese_query = False
    else:
        print(f"🔤 檢測到英文查詢，直接使用")
        translated_question = question
    
    # 擷取關鍵字 - 整合意圖推理的建議
    try:
        # 先嘗試使用意圖推理的建議關鍵字
        suggested_keywords = intent_analysis.get("建議關鍵字", [])
        key_entities = intent_analysis.get("關鍵實體", [])
        
        if suggested_keywords or key_entities:
            # 結合建議關鍵字和關鍵實體
            combined_suggested = list(set(suggested_keywords + key_entities))
            print(f"💡 使用意圖推理建議的關鍵字: {combined_suggested}")
            keywords = [kw.strip() for kw in combined_suggested if len(kw.strip()) > 1]
        else:
            # 後備：使用 LLM 擷取關鍵字
            structured_llm = llm.with_structured_output(Search)
            query = structured_llm.invoke(
                f"""請從使用者的問題中擷取有意義的關鍵詞：
                - 優先保留完整詞組，例如科系名稱「資訊工程」、機構名、地點、活動名稱等。
                - 若遇到人名，請只擷取純人名，不要包含職稱或身份稱呼詞。
                - 其餘關鍵詞可兩字為一單位。
                - 排除虛詞。

                使用者問題：{original_question}"""
            )
            
            keywords = [kw.strip() for kw in query.keywords if len(kw.strip()) > 1]
            print(f"📝 LLM擷取關鍵字: {keywords}")
        
    except Exception as e:
        print(f"❌ 關鍵字擷取失敗: {e}")
        keywords = []
    
    return {
        "question": translated_question,
        "original_question": original_question,
        "translated_question": translated_question,
        "is_chinese_query": is_chinese_query,
        "keywords": keywords,
        "intent_analysis": intent_analysis
    }

#並行檢索：Weaviate語義檢索 + Neo4j分類關鍵字檢索
def parallel_retrieve(state: State):
    translated_question = state["translated_question"]
    keywords = state["keywords"]
    
    print(f"\n🔄 開始並行檢索...")
    print(f"📝 Weaviate 查詢: {translated_question}")
    print(f"🔑 Neo4j 關鍵字: {keywords}")
    
    # 並行執行兩個檢索
    import concurrent.futures
    
    weaviate_results = []
    neo4j_results = []
    
    def weaviate_search_task():
        return hybrid_rag.weaviate_search(translated_question, limit=10)
    
    def neo4j_search_task():
        return hybrid_rag.neo4j_keyword_search(keywords, limit=10) 
    
    # 使用線程池並行執行
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        weaviate_future = executor.submit(weaviate_search_task)
        neo4j_future = executor.submit(neo4j_search_task)
        
        try:
            weaviate_results = weaviate_future.result(timeout=30)
        except Exception as e:
            print(f"⚠️ Weaviate檢索失敗: {e}")
            weaviate_results = []
        
        try:
            neo4j_results = neo4j_future.result(timeout=30)
        except Exception as e:
            print(f"⚠️ Neo4j檢索失敗: {e}")
            neo4j_results = []
    
    print(f"\n📊 並行檢索結果:")
    print(f"🔍 Weaviate路徑: {len(weaviate_results)} 筆結果")
    print(f"🔍 Neo4j路徑: {len(neo4j_results)} 筆結果")
    
    return {
        "weaviate_context": weaviate_results,
        "neo4j_context": neo4j_results
    }

#合併和去重兩個檢索路徑的結果
def merge_results(state: State):
    weaviate_docs = state["weaviate_context"]
    neo4j_docs = state["neo4j_context"]
    
    print(f"\n🔗 開始合併結果...")
    
    # 使用URL進行去重
    seen_urls = set()
    merged_docs = []
    
    # 優先加入 Weaviate 結果（語義相似度較高）
    for doc in weaviate_docs:
        url = doc.metadata.get('article_url', '')
        if url and url not in seen_urls:
            seen_urls.add(url)
            merged_docs.append(doc)
            print(f"✅ 加入Weaviate結果: {doc.metadata.get('article_title', 'No Title')[:50]}")
        elif not url:  # 沒有URL的也加入
            merged_docs.append(doc)
    
    # 加入 Neo4j 結果（避免重複）
    for doc in neo4j_docs:
        url = doc.metadata.get('article_url', '')
        if url and url not in seen_urls:
            seen_urls.add(url)
            merged_docs.append(doc)
            print(f"✅ 加入Neo4j結果: {doc.metadata.get('article_title', 'No Title')[:50]}")
        elif not url:  # 沒有URL的也加入
            merged_docs.append(doc)
    
    # 按相似度和來源進行排序
    def sort_key(doc):
        similarity = doc.metadata.get('similarity', 0)
        match_score = doc.metadata.get('match_score', 0)
        is_enhanced = doc.metadata.get('enhanced', False)
        source_priority = 0
        
        if 'Weaviate+Neo4j' in doc.metadata.get('source', ''):
            source_priority = 3  # 最高優先級
        elif 'Neo4j_Category' in doc.metadata.get('source', ''):
            source_priority = 2.5  # 分類搜尋優先於全域搜尋
        elif 'Neo4j_Global' in doc.metadata.get('source', ''):
            source_priority = 2
        else:
            source_priority = 1
        
        # 綜合分數：來源優先級 + 語義相似度 + 關鍵字匹配分數
        combined_score = source_priority + similarity + match_score
        return (combined_score, is_enhanced)
    
    merged_docs.sort(key=sort_key, reverse=True)
    
    # 限制最終結果數量
    final_docs = merged_docs[:15]
    
    print(f"🎯 最終合併結果: {len(final_docs)} 筆文檔")
    
    # 顯示前5筆結果概述
    for i, doc in enumerate(final_docs[:5], 1):
        source = doc.metadata.get('source', 'Unknown')
        similarity = doc.metadata.get('similarity', 0)
        match_score = doc.metadata.get('match_score', 0)
        title = doc.metadata.get('article_title', 'No Title')
        enhanced = doc.metadata.get('enhanced', False)
        
        print(f"  [{i}] {source} | 相似度: {similarity:.3f} | 匹配: {match_score:.3f} | {'增強' if enhanced else '基礎'} | {title[:30]}")
    
    return {"merged_context": final_docs}

# 混合RAG生成回答
def generate(state: State):
    docs = state["merged_context"]
    
    # 整理檢索內容
    context_text = ""
    for i, doc in enumerate(docs, 1):
        similarity = doc.metadata.get('similarity', 0)
        match_score = doc.metadata.get('match_score', 0)
        enhanced = doc.metadata.get('enhanced', False)
        source = doc.metadata.get('source', 'Unknown')
        content = doc.page_content
        article_url = doc.metadata.get('article_url', '')
        article_title = doc.metadata.get('article_title', '')
        
        context_text += f"[資料 {i}] 來源: {source} (相似度: {similarity:.3f}, 匹配: {match_score:.3f})\n"
        if article_title:
            context_text += f"文章標題: {article_title}\n"
        if article_url:
            context_text += f"文章網址: {article_url}\n"
        context_text += f"{content}\n\n"
    
    # 根據是否為中文查詢選擇不同的提示模板
    if state["is_chinese_query"]:
        # 中文查詢 - 用中文回答
        template = """你是國立聯合大學的智能助手，請根據以下混合檢索資料回答用戶問題。
        這些資料來自兩個檢索路徑：
        1. Weaviate ContentSummaryEn0804 向量語義搜尋 + Neo4j 圖譜增強
        2. Neo4j 分類關鍵字檢索（優先在預測分類中搜尋）+ 全域後備搜尋

        ## 混合檢索與增強資料：
        {context}

        ## 用戶原始問題（中文）：
        {original_question}

        ## 翻譯後的查詢問題（英文）：
        {translated_question}

        ## 關鍵字分析結果：
        擷取關鍵字: {keywords}

        ## 回答指引：
        1. **請用中文回答用戶的問題**
        2. 優先使用來源標註為 "Weaviate+Neo4j" 的增強資料
        3. 其次使用 "Neo4j_Category" 的分類搜尋結果
        4. 如有相關網址請提供
        5. 如果有聯絡資訊，請提供具體的聯絡方式（電話、信箱等）
        6. 如果有地址資訊，請提供詳細的地址位置
        7. 如果有部門資訊，請說明相關的部門和職責
        8. 優先引用相似度和匹配分數較高的資料
        9. 如果資料不足，請誠實說明，但盡可能提供相關資訊
        10. 回答要條理清晰，重要資訊用項目符號列出
        11. **重要：請不要在回答中加入任何資料編號引用**
        12. **直接使用資料內容回答問題，保持自然流暢**

        ## 回答："""
    else:
        # 英文查詢 - 用英文回答
        template = """You are an intelligent assistant for National United University. Please answer the user's question based on the following hybrid retrieval data.
        This data comes from two retrieval paths:
        1. Weaviate ContentSummaryEn0804 vector semantic search + Neo4j graph enhancement
        2. Neo4j category keyword search (prioritizing predicted categories) + global fallback search

        ## Hybrid Retrieval and Enhanced Data:
        {context}

        ## User Question:
        {original_question}

        ## Keywords Analysis:
        Extracted Keywords: {keywords}

        ## Answer Guidelines:
        1. **Please answer in English**
        2. Prioritize using enhanced data marked as "Weaviate+Neo4j" source
        3. Then use "Neo4j_Category" category search results
        4. Provide contact information, addresses, and department details when available
        5. Prioritize data with higher similarity and match scores
        6. If data is insufficient, explain honestly but provide relevant information
        7. Structure the answer clearly with bullet points for important information
        8. **Do not include any data source numbers in your answer**
        9. **Keep the answer natural and fluent**

        ## Answer:"""
    
    prompt = PromptTemplate.from_template(template)
    messages = prompt.invoke({
        "context": context_text,
        "original_question": state["original_question"],
        "translated_question": state.get("translated_question", state["original_question"]),
        "keywords": ", ".join(state.get("keywords", [])),
    })
    
    response = llm.invoke(messages)
    return {"answer": response.content}


# 建立增強的混合RAG流程 - 包含意圖推理
def create_enhanced_graph():
    enhanced_graph_builder = StateGraph(State).add_sequence([
        infer_intent,         
        enhanced_process_question,    
        parallel_retrieve, 
        merge_results,
        generate
    ])
    enhanced_graph_builder.add_edge(START, "infer_intent")
    return enhanced_graph_builder.compile()


# 增強混合RAG問答主函數 - 包含意圖推理
def ask_enhanced_hybrid_rag(question: str) -> str:
    start_time = time.time()
    
    # 使用增強流程圖
    enhanced_graph = create_enhanced_graph()
    result = enhanced_graph.invoke({"question": question, "original_question": question})
    
    end_time = time.time()
    
    print(f"⏱️ 總處理時間：{end_time - start_time:.2f} 秒")
    return result["answer"]



# 主程式執行
if __name__ == "__main__":
    print(f"\n{'='*70}")
    print(f"🎓 國立聯合大學 混合RAG問答系統 (簡化版)")
    print(f"{'='*70}")
    print(f"📊 系統架構: 雙路並行檢索 + 分類分析 + 結果融合")
    print(f"🛤️  路徑1: Weaviate語義檢索 → Neo4j圖譜增強")
    print(f"🛤️  路徑2: Neo4j分類關鍵字檢索 → 全域後備搜尋")
    print(f"🔗 結果融合: URL去重 + 多重分數排序")
    print(f"{'='*70}\n")
    
    
    # 檢查系統狀態
    weaviate_status = "✅ 正常" if hybrid_rag.weaviate_client else "❌ 失敗"
    neo4j_status = "✅ 正常" if hybrid_rag.neo4j_driver else "❌ 失敗"
    mistral_status = "✅ 已設定" if MISTRAL_API_KEY else "⚠️ 未設定"
    translation_file_status = "✅ 已載入" if hybrid_rag.translator.translation_dict else "❌ 載入失敗"
    
    print(f"🔗 Weaviate 連接: {weaviate_status}")
    print(f"🔗 Neo4j 連接: {neo4j_status}")
    print(f"🔤 Mistral 翻譯: {mistral_status}")
    print(f"📄 翻譯映射檔案: {translation_file_status}")
    
    
    if not MISTRAL_API_KEY:
        print("⚠️  警告: 未設定 MISTRAL_API_KEY，中文翻譯功能將無法使用")
    if not hybrid_rag.weaviate_client and not hybrid_rag.neo4j_driver:
        print("\n⚠️ 注意：所有數據庫連接失敗，系統將運行在演示模式")
    elif not hybrid_rag.weaviate_client:
        print("\n⚠️ Weaviate 連接失敗，將僅使用 Neo4j 關鍵字檢索")
    elif not hybrid_rag.neo4j_driver:
        print("\n⚠️ Neo4j 連接失敗，將僅使用 Weaviate 語義檢索")
    
    # 互動式問答
    try:
        while True:
            print("-" * 60)
            question = input("請輸入您的問題 (中文或英文，輸入 'exit' 退出): ")
            
            if question.lower() in ['exit', 'quit', '退出', '離開']:
                print("謝謝使用，再見！")
                break
            
            if not question.strip():
                continue
                
            print(f"\n🤖 正在處理...")
            try:
                answer = ask_enhanced_hybrid_rag(question)
                print(f"\n💡 回答:\n{answer}\n")
                        
            except Exception as e:
                print(f"處理問題時發生錯誤: {e}")
                traceback.print_exc()
                
    except KeyboardInterrupt:
        print(f"\n\n程式中斷，謝謝使用！")