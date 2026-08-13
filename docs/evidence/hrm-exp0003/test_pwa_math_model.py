#!/usr/bin/env python3
"""
Test PWA-Enhanced SmolLM-SEDD Math Model
Compare performance across all math domains
"""

import requests
import json
import time
from typing import Dict, List

class PWAMathTester:
    def __init__(self, base_url: str = "http://<gpu-host>:30968"):
        self.base_url = base_url
        print(f"🧮 PWA Math Model Tester initialized")
        print(f"🌐 Target URL: {base_url}")
    
    def test_prompt(self, prompt: str, description: str, max_tokens: int = 100) -> Dict:
        """Test a single math prompt"""
        print(f"\n🧠 Testing: {description}")
        print(f"❓ Prompt: {prompt}")
        
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.1,  # Low temp for precise math
            "show_reasoning": True
        }
        
        try:
            start_time = time.time()
            response = requests.post(f"{self.base_url}/generate", json=payload, timeout=30)
            response_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("generated_text", "")
                reasoning_count = result.get("reasoning_applications", 0)
                
                print(f"💭 Response: {generated_text}")
                print(f"🧠 Reasoning Applications: {reasoning_count}")
                print(f"⏱️  Response Time: {response_time:.2f}s")
                
                # Score the response quality (1-4 scale)
                quality_score = self.score_math_response(prompt, generated_text, description)
                print(f"📊 Quality Score: {quality_score}/4")
                
                return {
                    "prompt": prompt,
                    "description": description,
                    "response": generated_text,
                    "reasoning_count": reasoning_count,
                    "response_time": response_time,
                    "quality_score": quality_score,
                    "success": True
                }
            else:
                print(f"❌ Error {response.status_code}: {response.text}")
                return {
                    "prompt": prompt,
                    "description": description,
                    "success": False,
                    "error": f"HTTP {response.status_code}"
                }
        
        except Exception as e:
            print(f"❌ Exception: {str(e)}")
            return {
                "prompt": prompt,
                "description": description,
                "success": False,
                "error": str(e)
            }
    
    def score_math_response(self, prompt: str, response: str, domain: str) -> int:
        """Score math response quality (1-4 scale)"""
        response_lower = response.lower()
        
        # Check for mathematical coherence
        if not response or len(response.strip()) < 5:
            return 1  # No meaningful response
        
        # Domain-specific scoring
        if "arithmetic" in domain.lower():
            # Look for basic arithmetic operations
            if any(op in response for op in ["+", "-", "×", "*", "÷", "/", "="]):
                if any(digit in response for digit in "0123456789"):
                    return 4 if "=" in response else 3
                return 2
            return 1
        
        elif "word problem" in domain.lower():
            # Look for step-by-step reasoning
            steps = response.count("step")
            if steps >= 2:
                return 4
            elif steps >= 1:
                return 3
            elif any(word in response_lower for word in ["calculate", "solve", "find", "answer"]):
                return 2
            return 1
        
        elif "algebra" in domain.lower():
            # Look for algebraic operations
            if any(var in response for var in ["x", "y", "="]) and any(digit in response for digit in "0123456789"):
                return 4 if "x =" in response or "y =" in response else 3
            return 2 if any(op in response for op in ["+", "-", "×", "*"]) else 1
        
        elif "geometry" in domain.lower():
            # Look for area/geometric calculations
            if any(term in response_lower for term in ["area", "perimeter", "square units", "circumference"]):
                return 4 if any(op in response for op in ["×", "*", "="]) else 3
            return 2 if any(digit in response for digit in "0123456789") else 1
        
        # General math scoring
        if any(digit in response for digit in "0123456789") and any(op in response for op in ["+", "-", "×", "*", "÷", "/", "="]):
            return 3
        elif any(math_word in response_lower for math_word in ["calculate", "solve", "answer", "equals"]):
            return 2
        else:
            return 1
    
    def run_comprehensive_test(self) -> Dict:
        """Run comprehensive PWA math model test"""
        print("🚀 Starting Comprehensive PWA Math Test")
        print("=" * 70)
        
        # Test cases covering all 4 domains trained with PWA
        test_cases = [
            # Arithmetic Domain (PWA weight: 21.2%)
            ("What is 15 + 27?", "Arithmetic: Addition"),
            ("Calculate 84 - 39", "Arithmetic: Subtraction"), 
            ("What is 8 × 7?", "Arithmetic: Multiplication"),
            ("What is 96 ÷ 12?", "Arithmetic: Division"),
            
            # Word Problems Domain (PWA weight: 60.3% - strongest!)
            ("A train leaves City A at 60 mph and another leaves City B at 40 mph. They are 200 miles apart. When do they meet?", "Word Problem: Train Meeting"),
            ("Sarah has 24 apples and gives away 9. How many does she have left?", "Word Problem: Subtraction Story"),
            ("A car travels 180 miles in 4 hours. What is its speed?", "Word Problem: Speed Calculation"),
            
            # Algebra Domain (PWA weight: 0.4% - weakest, needs improvement)
            ("Solve for x: 3x + 7 = 19", "Algebra: Linear Equation"),
            ("What is 40% of 150?", "Algebra: Percentage"),
            
            # Geometry Domain (PWA weight: 18.2%)
            ("Find the area of a rectangle with length 12 and width 8", "Geometry: Rectangle Area"),
            ("Find the area of a triangle with base 10 and height 6", "Geometry: Triangle Area"),
            ("Find the circumference of a circle with radius 5 (use π = 3.14)", "Geometry: Circle Circumference"),
            
            # Cross-domain challenges
            ("If a rectangular garden is 15 feet long and 8 feet wide, and you want to put a fence around it, how much fencing do you need?", "Cross-domain: Geometry + Word Problem"),
            ("A pizza is cut into 8 equal slices. If you eat 3 slices, what percentage of the pizza did you eat?", "Cross-domain: Arithmetic + Algebra")
        ]
        
        results = []
        total_quality = 0
        total_reasoning = 0
        success_count = 0
        
        for i, (prompt, description) in enumerate(test_cases, 1):
            print(f"\n{'='*20} Test {i}/{len(test_cases)} {'='*20}")
            result = self.test_prompt(prompt, description)
            results.append(result)
            
            if result["success"]:
                success_count += 1
                total_quality += result["quality_score"]
                total_reasoning += result["reasoning_count"]
                
                # Brief pause between tests
                time.sleep(1)
        
        # Calculate final metrics
        avg_quality = total_quality / success_count if success_count > 0 else 0
        avg_reasoning = total_reasoning / success_count if success_count > 0 else 0
        success_rate = (success_count / len(test_cases)) * 100
        
        print(f"\n{'🎯 FINAL PWA MATH TEST RESULTS'}")
        print("=" * 70)
        print(f"✅ Success Rate: {success_rate:.1f}% ({success_count}/{len(test_cases)})")
        print(f"📊 Average Quality Score: {avg_quality:.2f}/4.0")
        print(f"🧠 Average Reasoning Applications: {avg_reasoning:.1f}")
        
        # Domain-specific analysis
        domain_results = {
            "arithmetic": [],
            "word_problem": [],
            "algebra": [],
            "geometry": [],
            "cross_domain": []
        }
        
        for result in results:
            if not result["success"]:
                continue
                
            desc = result["description"].lower()
            if "arithmetic" in desc:
                domain_results["arithmetic"].append(result["quality_score"])
            elif "word problem" in desc:
                domain_results["word_problem"].append(result["quality_score"])
            elif "algebra" in desc:
                domain_results["algebra"].append(result["quality_score"])
            elif "geometry" in desc:
                domain_results["geometry"].append(result["quality_score"])
            elif "cross-domain" in desc:
                domain_results["cross_domain"].append(result["quality_score"])
        
        print(f"\n📋 Domain Performance Analysis:")
        for domain, scores in domain_results.items():
            if scores:
                avg_score = sum(scores) / len(scores)
                print(f"  {domain.replace('_', ' ').title()}: {avg_score:.2f}/4.0 (n={len(scores)})")
        
        print(f"\n✨ PWA Weight Analysis:")
        print(f"  Word Problems: 60.3% weight → Expected best performance")
        print(f"  Arithmetic: 21.2% weight → Expected good performance")
        print(f"  Geometry: 18.2% weight → Expected good performance") 
        print(f"  Algebra: 0.4% weight → Expected weakest performance")
        
        return {
            "success_rate": success_rate,
            "average_quality": avg_quality,
            "average_reasoning": avg_reasoning,
            "domain_results": domain_results,
            "detailed_results": results
        }

def main():
    print("🧮 PWA-Enhanced SmolLM-SEDD Math Model Comprehensive Test")
    print("🚀 Testing Progressive Weight Averaging across 4 math domains")
    print("=" * 70)
    
    tester = PWAMathTester()
    results = tester.run_comprehensive_test()
    
    # Save detailed results
    with open("/home/user/development/diffusion_model/pwa_test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Detailed results saved to: pwa_test_results.json")
    print(f"\n🎉 PWA Math Model Test Complete!")

if __name__ == "__main__":
    main()