from neo4j import GraphDatabase
import time
import json
import os
from typing import List, Dict
from dotenv import load_dotenv
import statistics
import requests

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

# 載入環境變數
load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://172.29.96.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j0804")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "nuu-data-0804")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

class Neo4jPerformanceTester:
    
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.database = NEO4J_DATABASE
        
        # 可用的分類列表
        self.available_categories = [
            '人員與身份', '畢業與學位', '時間與行事曆', 'eng:英文專有名詞', 'nz:其他專有名詞', 
            '出國交換與海外學習', 'nt:組織機構名', '校園安全與健康', '文化與歷史', 
            '地址', '交通資訊', '電話', '餐飲與學餐', '就業與實習', 
            'nr:人名', '研究', '課程', '證照與考試', '服務', '入學', 
            '組織與管理', '活動', 'ns:地名', '校園', '其他', '系統與平台', 
            '校外住宿', '身份認證與證明文件', '學費與繳費', '獎學金', '科系'
        ]
    
    # 分析分類覆蓋度和預測準確性
    def _analyze_category_coverage(self, results: List[Dict]):
        print("\n" + "=" * 100)
        print("🎯 分類覆蓋度與預測準確性分析")
        print("=" * 100)
        
        # 統計 Mistral 預測的分類
        mistral_predicted_categories = set()
        neo4j_found_categories = set()
        
        for result in results:
            # 從第一輪結果中提取分類信息
            if result['details']['mistral_results']:
                mistral_cats = result['details']['mistral_results'][0].get('predicted_categories', [])
                mistral_predicted_categories.update(mistral_cats)
            
            if result['details']['neo4j_results']:
                neo4j_cats = result['details']['neo4j_results'][0].get('categories', [])
                neo4j_found_categories.update(neo4j_cats)
        
        print(f"📊 分類發現統計:")
        print(f"   Mistral 預測到的分類數: {len(mistral_predicted_categories)}/31")
        print(f"   Neo4j 找到的分類數: {len(neo4j_found_categories)}/31")
        
        print(f"\n🤖 Mistral 預測的分類:")
        for cat in sorted(mistral_predicted_categories):
            print(f"   ✓ {cat}")
        
        print(f"\n🔧 Neo4j 找到的分類:")
        for cat in sorted(neo4j_found_categories):
            print(f"   ✓ {cat}")
        
        # 分析預測準確性
        successful_predictions = 0
        total_predictions = 0
        
        for result in results:
            if result['details']['mistral_results'] and result['details']['neo4j_results']:
                mistral_cats = set(result['details']['mistral_results'][0].get('predicted_categories', []))
                neo4j_cats = set(result['details']['neo4j_results'][0].get('categories', []))
                
                if mistral_cats and neo4j_cats:
                    overlap = len(mistral_cats.intersection(neo4j_cats))
                    if overlap > 0:
                        successful_predictions += 1
                    total_predictions += 1
        
        if total_predictions > 0:
            accuracy = successful_predictions / total_predictions * 100
            print(f"\n🎯 Mistral 預測準確性: {accuracy:.1f}% ({successful_predictions}/{total_predictions})")
        
        # 未被測試到的分類
        all_available = set(self.available_categories)
        tested_categories = mistral_predicted_categories.union(neo4j_found_categories)
        untested = all_available - tested_categories
        
        if untested:
            print(f"\n❓ 未被測試到的分類 ({len(untested)} 個):")
            for cat in sorted(untested):
                print(f"   • {cat}")
            
            print(f"\n💡 建議補充測試這些分類的查詢關鍵字")

    def close(self):
        self.driver.close()
    
    # 【新增】Mistral 智能分類搜尋方法
    def mistral_category_search(self, keywords: List[str]) -> Dict:
        start_time = time.time()
        
        # 使用 Mistral AI 預測相關分類
        mistral_start = time.time()
        categories = self._predict_categories_with_mistral(keywords)
        mistral_time = time.time() - mistral_start
        
        with self.driver.session(database=self.database) as session:
            if not categories:
                # Mistral 沒有預測到分類，執行全域搜尋
                direct_start = time.time()
                urls = self._direct_search_internal(session, keywords)
                search_time = time.time() - direct_start
                total_time = time.time() - start_time
                
                return {
                    'method': 'mistral_fallback_to_direct',
                    'categories_found': 0,
                    'mistral_time': mistral_time,
                    'main_search_time': search_time,
                    'total_time': total_time,
                    'results_count': len(urls),
                    'urls': urls
                }
            
            # 在 Mistral 預測的分類內搜尋
            search_start = time.time()
            
            main_query = """
            // 在 Mistral 預測的分類下搜尋
            MATCH (cat:Category)
            WHERE cat.name IN $categories
            
            // 在分類下找關鍵字
            MATCH (cat)<-[:BELONGS_TO_CATEGORY]-(k:Keyword)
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
            
            RETURN DISTINCT a.url as article_url
            LIMIT 10
            """
            
            main_result = session.run(main_query, keywords=keywords, categories=categories)
            urls = [record["article_url"] for record in main_result]
            search_time = time.time() - search_start
            total_time = time.time() - start_time
            
            return {
                'method': 'mistral_category_search',
                'categories_found': len(categories),
                'predicted_categories': categories,
                'mistral_time': mistral_time,
                'main_search_time': search_time,
                'total_time': total_time,
                'results_count': len(urls),
                'urls': urls
            }
    
    # 使用 Mistral AI 預測關鍵字相關的分類
    def _predict_categories_with_mistral(self, keywords: List[str]) -> List[str]:
        try:
            prompt = f"""
            我有以下可用的分類列表：
            {', '.join(self.available_categories)}

            現在用戶搜尋的關鍵字是：{', '.join(keywords)}

            請分析這些關鍵字最可能屬於哪些分類，並且只返回JSON格式的結果：
            {{
                "categories": ["分類1", "分類2", ...]
            }}

            注意：
            1. 只返回存在於上述分類列表中的分類名稱
            2. 最多返回3個最相關的分類
            3. 如果沒有相關分類，返回空陣列
            4. 請只返回JSON，不要其他文字
            """
            
            response = call_mistral(prompt)
            content = response['choices'][0]['message']['content'].strip()
            
            # 嘗試解析 JSON 回應，處理可能的 markdown 格式
            try:
                # 移除可能的 markdown 代碼塊標記
                if content.startswith('```json'):
                    content = content.replace('```json', '').replace('```', '').strip()
                elif content.startswith('```'):
                    content = content.replace('```', '').strip()
                
                result = json.loads(content)
                predicted_categories = result.get('categories', [])
                
                # 驗證預測的分類是否在可用列表中
                valid_categories = [cat for cat in predicted_categories 
                                 if cat in self.available_categories]
                
                print(f"✅ Mistral 成功預測分類: {valid_categories}")
                return valid_categories[:3]  # 最多返回3個分類
                
            except json.JSONDecodeError:
                print(f"❌ Mistral 回應解析失敗: {content}")
                return []
                
        except Exception as e:
            print(f"Mistral AI 預測分類失敗: {e}")
            return []
    
    # Neo4j 原生分類搜尋方法
    def neo4j_category_search(self, keywords: List[str]) -> Dict:
        start_time = time.time()
        
        with self.driver.session(database=self.database) as session:
            # 第一步：在 Neo4j 中找分類
            category_query = """
            MATCH (k:Keyword)-[:BELONGS_TO_CATEGORY]->(c:Category)
            WHERE any(kw IN $keywords WHERE 
                toLower(k.name) CONTAINS toLower(kw) OR 
                toLower(kw) CONTAINS toLower(k.name))
            RETURN DISTINCT c.name as category_name
            """
            
            category_result = session.run(category_query, keywords=keywords)
            categories = [record["category_name"] for record in category_result]
            category_search_time = time.time() - start_time
            
            if not categories:
                # 沒有找到分類，執行全域搜尋
                direct_start = time.time()
                urls = self._direct_search_internal(session, keywords)
                search_time = time.time() - direct_start
                total_time = time.time() - start_time
                
                return {
                    'method': 'neo4j_fallback_to_direct',
                    'categories_found': 0,
                    'category_search_time': category_search_time,
                    'main_search_time': search_time,
                    'total_time': total_time,
                    'results_count': len(urls),
                    'urls': urls
                }
            
            # 第二步：在分類內搜尋
            search_start = time.time()
            
            main_query = """
            MATCH (cat:Category)
            WHERE cat.name IN $categories
            
            MATCH (cat)<-[:BELONGS_TO]-(k:Keyword)
            WHERE any(kw IN $keywords WHERE 
                toLower(k.name) CONTAINS toLower(kw) OR 
                toLower(kw) CONTAINS toLower(k.name))
            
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
            
            RETURN DISTINCT a.url as article_url
            LIMIT 10
            """
            
            main_result = session.run(main_query, keywords=keywords, categories=categories)
            urls = [record["article_url"] for record in main_result]
            search_time = time.time() - search_start
            total_time = time.time() - start_time
            
            return {
                'method': 'neo4j_category_search',
                'categories_found': len(categories),
                'categories': categories,
                'category_search_time': category_search_time,
                'main_search_time': search_time,
                'total_time': total_time,
                'results_count': len(urls),
                'urls': urls
            }
    
    # 直接搜尋方法
    def direct_search(self, keywords: List[str]) -> Dict:
        start_time = time.time()
        
        with self.driver.session(database=self.database) as session:
            urls = self._direct_search_internal(session, keywords)
            total_time = time.time() - start_time
            
            return {
                'method': 'direct_search',
                'total_time': total_time,
                'results_count': len(urls),
                'urls': urls
            }
    
    # 內部直接搜尋實作
    def _direct_search_internal(self, session, keywords: List[str]) -> List[str]:
        cypher = """
        MATCH (k:Keyword)
        WHERE any(kw IN $keywords WHERE 
            toLower(k.name) CONTAINS toLower(kw) OR 
            toLower(kw) CONTAINS toLower(k.name))
        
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
        
        RETURN DISTINCT a.url as article_url
        LIMIT 10
        """
        
        result = session.run(cypher, keywords=keywords)
        return [record["article_url"] for record in result]
    
    # 執行完整的三方法比較測試
    def run_comprehensive_test(self, test_cases: List[List[str]], rounds: int = 3):
        print("=" * 100)
        print("Neo4j 三種搜尋方法全面性能比較測試")
        print("1. Mistral 智能分類搜尋")
        print("2. Neo4j 原生分類搜尋") 
        print("3. 直接搜尋")
        print("=" * 100)
        
        all_results = []
        
        for i, keywords in enumerate(test_cases, 1):
            print(f"\n🔍 測試案例 {i}: {keywords}")
            print("-" * 80)
            
            mistral_times = []
            neo4j_times = []
            direct_times = []
            
            case_details = {
                'keywords': keywords,
                'mistral_results': [],
                'neo4j_results': [],
                'direct_results': []
            }
            
            for round_num in range(rounds):
                print(f"\n--- 第 {round_num + 1} 輪測試 ---")
                
                # 1. 測試 Mistral 智能分類搜尋
                try:
                    mistral_result = self.mistral_category_search(keywords)
                    mistral_times.append(mistral_result['total_time'])
                    case_details['mistral_results'].append(mistral_result)
                    
                    print(f"🤖 Mistral 分類搜尋: {mistral_result['total_time']:.4f}s")
                    print(f"   - AI 預測時間: {mistral_result.get('mistral_time', 0):.4f}s")
                    print(f"   - 資料庫搜尋: {mistral_result.get('main_search_time', 0):.4f}s")
                    print(f"   - 預測分類: {mistral_result.get('predicted_categories', [])}")
                    print(f"   - 結果數量: {mistral_result['results_count']}")
                    
                except Exception as e:
                    print(f"❌ Mistral 搜尋失敗: {e}")
                    mistral_times.append(float('inf'))
                
                # 2. 測試 Neo4j 原生分類搜尋
                neo4j_result = self.neo4j_category_search(keywords)
                neo4j_times.append(neo4j_result['total_time'])
                case_details['neo4j_results'].append(neo4j_result)
                
                print(f"🔧 Neo4j 分類搜尋: {neo4j_result['total_time']:.4f}s")
                print(f"   - 找分類時間: {neo4j_result.get('category_search_time', 0):.4f}s")
                print(f"   - 主搜尋時間: {neo4j_result.get('main_search_time', 0):.4f}s")
                print(f"   - 找到分類: {neo4j_result.get('categories', [])}")
                print(f"   - 結果數量: {neo4j_result['results_count']}")
                
                # 3. 測試直接搜尋
                direct_result = self.direct_search(keywords)
                direct_times.append(direct_result['total_time'])
                case_details['direct_results'].append(direct_result)
                
                print(f"⚡ 直接搜尋: {direct_result['total_time']:.4f}s")
                print(f"   - 結果數量: {direct_result['results_count']}")
                
                # 計算結果重疊度
                if round_num == 0:  # 只在第一輪計算重疊度
                    self._calculate_overlap(mistral_result, neo4j_result, direct_result)
            
            # 計算統計數據 (排除失敗的測試)
            valid_mistral_times = [t for t in mistral_times if t != float('inf')]
            avg_mistral = statistics.mean(valid_mistral_times) if valid_mistral_times else float('inf')
            avg_neo4j = statistics.mean(neo4j_times)
            avg_direct = statistics.mean(direct_times)
            
            case_summary = {
                'keywords': keywords,
                'avg_mistral_time': avg_mistral,
                'avg_neo4j_time': avg_neo4j,
                'avg_direct_time': avg_direct,
                'mistral_success_rate': len(valid_mistral_times) / rounds * 100,
                'details': case_details
            }
            
            all_results.append(case_summary)
            
            # 輸出本案例統計
            print(f"\n📊 案例 {i} 統計摘要:")
            print(f"   Mistral 智能搜尋: {avg_mistral:.4f}s (成功率: {case_summary['mistral_success_rate']:.1f}%)")
            print(f"   Neo4j 分類搜尋: {avg_neo4j:.4f}s")
            print(f"   直接搜尋: {avg_direct:.4f}s")
            
            # 判斷最快方法
            times = {'Mistral': avg_mistral, 'Neo4j': avg_neo4j, '直接': avg_direct}
            fastest = min(times, key=times.get)
            print(f"   🏆 最快方法: {fastest} ({times[fastest]:.4f}s)")
        
        # 整體分析 + 分類覆蓋度分析
        self._print_comprehensive_analysis(all_results)
        self._analyze_category_coverage(all_results)
        
        return all_results
    
    # 計算結果重疊度
    def _calculate_overlap(self, mistral_result, neo4j_result, direct_result):
        mistral_urls = set(mistral_result.get('urls', []))
        neo4j_urls = set(neo4j_result.get('urls', []))
        direct_urls = set(direct_result.get('urls', []))
        
        print(f"\n📈 結果重疊度分析:")
        
        # 計算各種重疊
        mistral_neo4j = len(mistral_urls.intersection(neo4j_urls))
        mistral_direct = len(mistral_urls.intersection(direct_urls))
        neo4j_direct = len(neo4j_urls.intersection(direct_urls))
        all_three = len(mistral_urls.intersection(neo4j_urls).intersection(direct_urls))
        
        total_unique = len(mistral_urls.union(neo4j_urls).union(direct_urls))
        
        print(f"   Mistral ∩ Neo4j: {mistral_neo4j} 筆")
        print(f"   Mistral ∩ 直接: {mistral_direct} 筆") 
        print(f"   Neo4j ∩ 直接: {neo4j_direct} 筆")
        print(f"   三方法共同: {all_three} 筆")
        print(f"   總不重複結果: {total_unique} 筆")
    
    # 輸出全面分析結果
    def _print_comprehensive_analysis(self, results: List[Dict]):
        print("\n" + "=" * 100)
        print("🎯 全面測試分析結果")
        print("=" * 100)
        
        # 計算平均性能
        valid_mistral_times = [r['avg_mistral_time'] for r in results 
                              if r['avg_mistral_time'] != float('inf')]
        neo4j_times = [r['avg_neo4j_time'] for r in results]
        direct_times = [r['avg_direct_time'] for r in results]
        
        if valid_mistral_times:
            avg_mistral = statistics.mean(valid_mistral_times)
            print(f"📊 平均執行時間:")
            print(f"   Mistral 智能搜尋: {avg_mistral:.4f}s")
            print(f"   Neo4j 分類搜尋: {statistics.mean(neo4j_times):.4f}s")
            print(f"   直接搜尋: {statistics.mean(direct_times):.4f}s")
            
            # 統計最快方法的案例數
            mistral_wins = sum(1 for r in results if r['avg_mistral_time'] == 
                             min(r['avg_mistral_time'], r['avg_neo4j_time'], r['avg_direct_time']))
            neo4j_wins = sum(1 for r in results if r['avg_neo4j_time'] == 
                            min(r['avg_mistral_time'], r['avg_neo4j_time'], r['avg_direct_time']))
            direct_wins = sum(1 for r in results if r['avg_direct_time'] == 
                             min(r['avg_mistral_time'], r['avg_neo4j_time'], r['avg_direct_time']))
            
            print(f"\n🏆 最快方法統計:")
            print(f"   Mistral 智能搜尋最快: {mistral_wins} 次")
            print(f"   Neo4j 分類搜尋最快: {neo4j_wins} 次")
            print(f"   直接搜尋最快: {direct_wins} 次")
            
            # 成功率統計
            success_rates = [r['mistral_success_rate'] for r in results]
            avg_success_rate = statistics.mean(success_rates)
            print(f"\n✅ Mistral 成功率: {avg_success_rate:.1f}%")
            
        else:
            print("❌ Mistral 智能搜尋在所有測試中都失敗了")
        
        # 建議
        print(f"\n💡 建議:")
        if valid_mistral_times and avg_mistral < statistics.mean(neo4j_times) and avg_mistral < statistics.mean(direct_times):
            print("   ✅ 建議採用 Mistral 智能分類搜尋，具備最佳語義理解能力")
        elif statistics.mean(neo4j_times) < statistics.mean(direct_times):
            print("   ⚖️ 建議採用 Neo4j 分類搜尋，在本地運算中表現較佳")
        else:
            print("   🚀 建議保持直接搜尋，最簡單且效能不錯")

# 資料庫結構分析
def analyze_database_structure():
    tester = Neo4jPerformanceTester()
    
    with tester.driver.session(database=tester.database) as session:
        print("=" * 80)
        print("📋 資料庫結構分析")
        print("=" * 80)
        
        # 統計節點數量
        stats_query = """
        CALL () {
            MATCH (a:Article) RETURN count(a) as articles
        }
        CALL () {
            MATCH (k:Keyword) RETURN count(k) as keywords  
        }
        CALL () {
            MATCH (c:Category) RETURN count(c) as categories
        }
        CALL () {
            MATCH ()-[:BELONGS_TO_CATEGORY]->() RETURN count(*) as keyword_category_rels
        }
        CALL () {
            MATCH ()-[:HAS_KEYWORD]->() RETURN count(*) as article_keyword_rels
        }
        RETURN articles, keywords, categories, keyword_category_rels, article_keyword_rels
        """
        result = session.run(stats_query).single()
        
        print(f"📄 Article 節點數: {result['articles']:,}")
        print(f"🔑 Keyword 節點數: {result['keywords']:,}")
        print(f"📁 Category 節點數: {result['categories']:,}")
        print(f"🔗 Keyword→Category 關係數: {result['keyword_category_rels']:,}")
        print(f"🔗 Article→Keyword 關係數: {result['article_keyword_rels']:,}")
        
        # 分類覆蓋率
        coverage_ratio = result['keyword_category_rels'] / result['keywords'] * 100 if result['keywords'] > 0 else 0
        print(f"📊 關鍵字分類覆蓋率: {coverage_ratio:.2f}%")
        
        # 平均每個分類的關鍵字數量
        avg_keywords_per_category = result['keyword_category_rels'] / result['categories'] if result['categories'] > 0 else 0
        print(f"📊 平均每分類關鍵字數: {avg_keywords_per_category:.2f}")
        
        # 分析資料分佈，特別針對27K文章規模
        distribution_query = """
        MATCH (c:Category)<-[:BELONGS_TO_CATEGORY]-(k:Keyword)<-[:HAS_KEYWORD]-(a:Article)
        WITH c, count(DISTINCT a) as article_count, count(DISTINCT k) as keyword_count
        RETURN c.name as category, article_count, keyword_count
        ORDER BY article_count DESC
        LIMIT 10
        """
        
        dist_result = session.run(distribution_query)
        
        print(f"\n📊 前10大分類的文章分佈:")
        print(f"{'排名':<4} {'分類':<20} {'文章數':<8} {'關鍵字數':<8}")
        print("-" * 45)
        
        for i, record in enumerate(dist_result, 1):
            category = record["category"]
            articles = record["article_count"] 
            keywords = record["keyword_count"]
            print(f"{i:<4} {category:<20} {articles:<8,} {keywords:<8}")
        
        # 顯示分類列表
        categories_query = "MATCH (c:Category) RETURN c.name ORDER BY c.name"
        categories_result = session.run(categories_query)
        categories = [record["c.name"] for record in categories_result]
        
        print(f"\n📁 現有分類列表 ({len(categories)} 個):")
        for i, cat in enumerate(categories, 1):
            print(f"   {i:2d}. {cat}")
    
    tester.close()

# 主測試函數
def main():
    print("🚀 開始 Neo4j 三種搜尋方法性能測試...")
    
    # 檢查環境變數
    if not MISTRAL_API_KEY:
        print("❌ 警告：未設定 MISTRAL_API_KEY，Mistral 搜尋將會失敗")
        print("請在 .env 檔案中設定: MISTRAL_API_KEY=your_api_key")
    
    # 先分析資料庫結構
    analyze_database_structure()
    
    # 根據31個分類設計的全面測試案例
    test_cases = [
        # 科系相關測試
        ["資訊工程"],                    # 科系
        ["機械工程", "系所"],            # 科系 + 組織概念
        ["電機工程", "介紹"],            # 科系 + 資訊需求
        
        # 課程相關測試  
        ["課程", "選課"],                # 課程
        ["必修", "學分"],                # 課程 + 學位概念
        ["通識", "時間表"],              # 課程 + 時間概念
        
        # 人員與身份
        ["教授", "聯絡"],                # 人員與身份
        ["學生", "身份證明"],            # 人員與身份 + 證明文件
        ["職員", "辦公室"],              # 人員與身份 + 組織
        
        # 畢業與學位
        ["畢業", "學分"],                # 畢業與學位
        ["學位", "證書"],                # 畢業與學位 + 證明
        ["論文", "口試"],                # 畢業與學位 + 研究
        
        # 時間與行事曆
        ["行事曆", "學期"],              # 時間與行事曆
        ["考試", "時間"],                # 時間與行事曆 + 考試
        ["假期", "休息"],                # 時間與行事曆
        
        # 出國交換與海外學習
        ["交換", "申請"],                # 出國交換與海外學習
        ["留學", "獎學金"],              # 出國交換 + 獎學金
        
        # 校園安全與健康
        ["安全", "緊急"],                # 校園安全與健康
        ["健康", "醫務"],                # 校園安全與健康
        
        # 文化與歷史
        ["校史", "創校"],                # 文化與歷史
        ["傳統", "典禮"],                # 文化與歷史 + 活動
        
        # 地址與交通
        ["地址", "位置"],                # 地址
        ["交通", "公車"],                # 交通資訊
        ["停車", "汽車"],                # 交通資訊
        
        # 聯絡方式
        ["電話", "分機"],                # 電話
        ["聯絡", "email"],               # 電話 + 服務
        
        # 餐飲與生活
        ["餐廳", "菜單"],                # 餐飲與學餐
        ["美食", "價格"],                # 餐飲與學餐
        
        # 就業與實習
        ["實習", "工作"],                # 就業與實習
        ["就業", "職缺"],                # 就業與實習
        ["履歷", "面試"],                # 就業與實習
        
        # 研究相關
        ["研究", "計畫"],                # 研究
        ["實驗室", "設備"],              # 研究 + 校園
        ["專利", "技轉"],                # 研究 + 服務
        
        # 證照與考試
        ["證照", "考試"],                # 證照與考試
        ["檢定", "報名"],                # 證照與考試 + 服務
        
        # 服務相關
        ["服務", "申請"],                # 服務
        ["辦理", "手續"],                # 服務
        
        # 入學招生
        ["招生", "簡章"],                # 入學
        ["報名", "甄試"],                # 入學
        ["新生", "註冊"],                # 入學 + 服務
        
        # 組織與管理
        ["組織", "架構"],                # 組織與管理
        ["主管", "職務"],                # 組織與管理 + 人員
        
        # 活動相關
        ["活動", "報名"],                # 活動
        ["社團", "招募"],                # 活動 + 組織
        ["競賽", "比賽"],                # 活動
        
        # 校園設施
        ["校園", "建築"],                # 校園
        ["設施", "場地"],                # 校園
        ["圖書館", "開放時間"],          # 校園 + 時間
        
        # 系統與平台
        ["系統", "登入"],                # 系統與平台
        ["平台", "網站"],                # 系統與平台
        ["密碼", "帳號"],                # 系統與平台 + 身份認證
        
        # 住宿相關
        ["宿舍", "申請"],                # 校外住宿
        ["租屋", "房東"],                # 校外住宿
        
        # 身份認證與證明
        ["學生證", "補發"],              # 身份認證與證明文件
        ["成績單", "申請"],              # 身份認證與證明文件
        
        # 學費與繳費
        ["學費", "繳費"],                # 學費與繳費
        ["費用", "收據"],                # 學費與繳費
        
        # 獎學金
        ["獎學金", "申請"],              # 獎學金
        ["助學金", "補助"],              # 獎學金
        
        # 其他雜項
        ["其他", "問題"],                # 其他
        ["幫助", "協助"],                # 其他 + 服務
        
        # 特殊分類測試
        ["English", "course"],           # eng(英文) 分類測試
        ["學校", "行政"],    # nt(組織機構名) 分類測試  
        ["API", "protocol"],             # nz(其他專有名詞) 分類測試
        ["王能中", "李國川"],            # nr(人名) 分類測試
        ["苗栗", "八甲"],                # ns(地名) 分類測試
    ]
    
    tester = Neo4jPerformanceTester()
    
    try:
        # 執行完整的三方法比較測試
        results = tester.run_comprehensive_test(test_cases, rounds=3)
        
        # 儲存詳細結果
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f'comprehensive_search_test_{timestamp}.json'
        
        # 準備儲存的資料 (移除不能序列化的內容)
        save_results = []
        for result in results:
            save_result = {
                'keywords': result['keywords'],
                'avg_mistral_time': result['avg_mistral_time'] if result['avg_mistral_time'] != float('inf') else None,
                'avg_neo4j_time': result['avg_neo4j_time'],
                'avg_direct_time': result['avg_direct_time'],
                'mistral_success_rate': result['mistral_success_rate']
            }
            save_results.append(save_result)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(save_results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 詳細測試結果已儲存至: {filename}")
        
    except Exception as e:
        print(f"❌ 測試過程發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        tester.close()

if __name__ == "__main__":
    main()