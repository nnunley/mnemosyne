#!/usr/bin/env python3
"""
Memory Manager for Hybrid MCP System

Implements continuous memory compaction while maintaining detailed audit logs.
Manages context windows, conversation compression, and persistent storage.
"""

import asyncio
import json
import gzip
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import hashlib

from react_agent import ReACTTrace, ReACTStep


class CompactionStrategy(Enum):
    TIME_BASED = "time_based"           # Compact by age
    TOKEN_BASED = "token_based"         # Compact by token count
    IMPORTANCE_BASED = "importance"     # Compact by importance score
    HYBRID = "hybrid"                   # Combined approach


@dataclass
class InteractionRecord:
    """Complete record of a user interaction."""
    interaction_id: str
    timestamp: datetime
    user_input: str
    task_analysis: Dict[str, Any]
    reasoning_trace: List[ReACTTrace]
    execution_result: Dict[str, Any]
    service_used: str
    execution_time: float
    success: bool
    importance_score: float = 0.0
    tokens_estimate: int = 0
    
    def __post_init__(self):
        if self.tokens_estimate == 0:
            self.tokens_estimate = self.estimate_tokens()
        if self.importance_score == 0.0:
            self.importance_score = self.calculate_importance()
    
    def estimate_tokens(self) -> int:
        """Estimate token count for this interaction."""
        text_content = (
            self.user_input +
            json.dumps(self.task_analysis) +
            " ".join([trace.content for trace in self.reasoning_trace]) +
            str(self.execution_result)
        )
        return len(text_content.split()) * 1.3  # Rough estimate
    
    def calculate_importance(self) -> float:
        """Calculate importance score for this interaction."""
        score = 0.0
        
        # Base score for successful completion
        if self.success:
            score += 0.3
        
        # Complex tasks are more important
        complexity = self.task_analysis.get('complexity', 0.5)
        score += complexity * 0.2
        
        # Learning opportunities (failures, fallbacks) are important
        if not self.success:
            score += 0.2  # Failed tasks teach us about limitations
        
        execution_metadata = self.execution_result.get('execution_metadata', {})
        if execution_metadata.get('fallback_used'):
            score += 0.15  # Fallback usage teaches about service reliability
        
        # Novel task types are more important
        patterns = self.task_analysis.get('matched_patterns', [])
        if not patterns:
            score += 0.1  # Novel tasks without clear patterns
        
        # Errors and exceptions are important for learning
        if 'error' in self.execution_result:
            score += 0.25
        
        return min(score, 1.0)


@dataclass  
class CompactedMemory:
    """Compacted memory segment representing multiple interactions."""
    segment_id: str
    timestamp_range: Tuple[datetime, datetime]
    interaction_count: int
    summary: str
    key_learnings: List[str]
    service_statistics: Dict[str, Any]
    original_tokens: int
    compacted_tokens: int
    compression_ratio: float


class MemoryManager:
    """
    Manages conversation memory with continuous compaction and detailed logging.
    """
    
    def __init__(self, 
                 workspace_dir: Path = None,
                 max_active_tokens: int = 50000,
                 compaction_threshold: int = 40000,
                 strategy: CompactionStrategy = CompactionStrategy.HYBRID):
        
        self.workspace_dir = workspace_dir or Path("mcp_agents/memory")
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_active_tokens = max_active_tokens
        self.compaction_threshold = compaction_threshold
        self.strategy = strategy
        
        # Active memory (in working context)
        self.active_interactions: List[InteractionRecord] = []
        self.compacted_segments: List[CompactedMemory] = []
        
        # File paths
        self.audit_log_path = self.workspace_dir / "audit_log.jsonl"
        self.compacted_memory_path = self.workspace_dir / "compacted_memory.json"
        self.session_log_path = self.workspace_dir / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        
        # Statistics
        self.stats = {
            'total_interactions': 0,
            'total_compactions': 0,
            'total_tokens_processed': 0,
            'total_tokens_saved': 0,
            'compression_ratio': 0.0
        }
        
        # Load existing memory
        self._load_compacted_memory()
        
        logger = logging.getLogger(__name__)
        logger.info(f"📚 Memory Manager initialized: {self.workspace_dir}")
    
    async def record_interaction(self, 
                                interaction_id: str,
                                user_input: str,
                                task_analysis: Dict[str, Any],
                                reasoning_trace: List[ReACTTrace],
                                execution_result: Dict[str, Any]) -> InteractionRecord:
        """Record a new interaction and trigger compaction if needed."""
        
        # Create interaction record
        record = InteractionRecord(
            interaction_id=interaction_id,
            timestamp=datetime.now(),
            user_input=user_input,
            task_analysis=task_analysis,
            reasoning_trace=reasoning_trace,
            execution_result=execution_result,
            service_used=execution_result.get('execution_metadata', {}).get('service_used', 'unknown'),
            execution_time=execution_result.get('execution_metadata', {}).get('total_execution_time', 0),
            success=execution_result.get('success', False)
        )
        
        # Add to active memory
        self.active_interactions.append(record)
        
        # Log to audit trail (permanent record)
        await self._write_audit_log(record)
        
        # Log to session file
        await self._write_session_log(record)
        
        # Update statistics
        self.stats['total_interactions'] += 1
        self.stats['total_tokens_processed'] += record.tokens_estimate
        
        # Check if compaction is needed
        current_tokens = sum(interaction.tokens_estimate for interaction in self.active_interactions)
        if current_tokens > self.compaction_threshold:
            await self._trigger_compaction()
        
        return record
    
    async def _trigger_compaction(self):
        """Trigger memory compaction based on configured strategy."""
        logger = logging.getLogger(__name__)
        logger.info("🗜️  Triggering memory compaction...")
        
        if self.strategy == CompactionStrategy.HYBRID:
            await self._hybrid_compaction()
        elif self.strategy == CompactionStrategy.TIME_BASED:
            await self._time_based_compaction()
        elif self.strategy == CompactionStrategy.IMPORTANCE_BASED:
            await self._importance_based_compaction()
        elif self.strategy == CompactionStrategy.TOKEN_BASED:
            await self._token_based_compaction()
    
    async def _hybrid_compaction(self):
        """Hybrid compaction combining multiple strategies."""
        if len(self.active_interactions) < 5:
            return  # Not enough interactions to compact
        
        # Sort interactions by a combined score
        def compaction_score(interaction: InteractionRecord) -> float:
            # Higher score = more likely to be compacted (removed from active memory)
            age_hours = (datetime.now() - interaction.timestamp).total_seconds() / 3600
            age_score = min(age_hours / 24, 1.0) * 0.4  # Older = higher score
            
            # Lower importance = higher compaction score
            importance_score = (1.0 - interaction.importance_score) * 0.3
            
            # Failed tasks can be compacted more aggressively if not recent
            failure_score = 0.2 if not interaction.success and age_hours > 2 else 0.0
            
            # Large interactions are compacted more aggressively
            size_score = min(interaction.tokens_estimate / 5000, 1.0) * 0.1
            
            return age_score + importance_score + failure_score + size_score
        
        # Sort by compaction score (highest first)
        sorted_interactions = sorted(self.active_interactions, 
                                   key=compaction_score, reverse=True)
        
        # Determine how many to compact
        current_tokens = sum(i.tokens_estimate for i in self.active_interactions)
        target_tokens = self.max_active_tokens * 0.7  # Target 70% of max
        
        interactions_to_compact = []
        remaining_tokens = current_tokens
        
        for interaction in sorted_interactions:
            if remaining_tokens <= target_tokens:
                break
            
            # Always keep the most recent and most important interactions
            if (interaction.importance_score > 0.7 or 
                (datetime.now() - interaction.timestamp).total_seconds() < 1800):  # 30 minutes
                continue
            
            interactions_to_compact.append(interaction)
            remaining_tokens -= interaction.tokens_estimate
        
        if interactions_to_compact:
            await self._compact_interactions(interactions_to_compact)
    
    async def _compact_interactions(self, interactions: List[InteractionRecord]):
        """Compact a list of interactions into a summary."""
        if not interactions:
            return
        
        logger = logging.getLogger(__name__)
        logger.info(f"🗜️  Compacting {len(interactions)} interactions...")
        
        # Create compacted memory segment
        segment_id = f"segment_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(str(interactions[0].interaction_id).encode()).hexdigest()[:8]}"
        
        # Time range
        timestamps = [i.timestamp for i in interactions]
        time_range = (min(timestamps), max(timestamps))
        
        # Generate summary
        summary = await self._generate_summary(interactions)
        
        # Extract key learnings
        key_learnings = await self._extract_key_learnings(interactions)
        
        # Service statistics
        service_stats = self._analyze_service_usage(interactions)
        
        # Calculate compression
        original_tokens = sum(i.tokens_estimate for i in interactions)
        compacted_tokens = len(summary.split()) * 1.3  # Estimate for summary
        compression_ratio = compacted_tokens / original_tokens if original_tokens > 0 else 0
        
        compacted_segment = CompactedMemory(
            segment_id=segment_id,
            timestamp_range=time_range,
            interaction_count=len(interactions),
            summary=summary,
            key_learnings=key_learnings,
            service_statistics=service_stats,
            original_tokens=int(original_tokens),
            compacted_tokens=int(compacted_tokens),
            compression_ratio=compression_ratio
        )
        
        # Add to compacted segments
        self.compacted_segments.append(compacted_segment)
        
        # Remove from active memory
        interaction_ids = {i.interaction_id for i in interactions}
        self.active_interactions = [
            i for i in self.active_interactions 
            if i.interaction_id not in interaction_ids
        ]
        
        # Update statistics
        self.stats['total_compactions'] += 1
        self.stats['total_tokens_saved'] += int(original_tokens - compacted_tokens)
        self.stats['compression_ratio'] = (
            self.stats['total_tokens_saved'] / self.stats['total_tokens_processed']
            if self.stats['total_tokens_processed'] > 0 else 0
        )
        
        # Save compacted memory
        await self._save_compacted_memory()
        
        logger.info(f"✅ Compacted {len(interactions)} interactions into segment {segment_id}")
        logger.info(f"📊 Compression: {original_tokens} → {compacted_tokens} tokens ({compression_ratio:.1%})")
    
    async def _generate_summary(self, interactions: List[InteractionRecord]) -> str:
        """Generate a summary of multiple interactions."""
        # Task types and patterns
        task_types = {}
        services_used = {}
        outcomes = {'success': 0, 'failure': 0}
        
        for interaction in interactions:
            # Analyze task patterns
            patterns = interaction.task_analysis.get('matched_patterns', [])
            for pattern in patterns:
                pattern_name = pattern.get('pattern', 'unknown')
                task_types[pattern_name] = task_types.get(pattern_name, 0) + 1
            
            # Service usage
            service = interaction.service_used
            services_used[service] = services_used.get(service, 0) + 1
            
            # Outcomes
            if interaction.success:
                outcomes['success'] += 1
            else:
                outcomes['failure'] += 1
        
        # Time range
        start_time = min(i.timestamp for i in interactions)
        end_time = max(i.timestamp for i in interactions)
        duration = end_time - start_time
        
        summary = f"""Compacted Memory Segment ({len(interactions)} interactions)
Time Range: {start_time.strftime('%Y-%m-%d %H:%M')} - {end_time.strftime('%H:%M')} ({duration})

Task Distribution:
{chr(10).join(f'• {task}: {count} tasks' for task, count in task_types.items())}

Service Usage:
{chr(10).join(f'• {service}: {count} tasks' for service, count in services_used.items())}

Outcomes: {outcomes['success']} successful, {outcomes['failure']} failed

Average Complexity: {sum(i.task_analysis.get('complexity', 0.5) for i in interactions) / len(interactions):.2f}
Average Execution Time: {sum(i.execution_time for i in interactions) / len(interactions):.2f}s"""
        
        return summary
    
    async def _extract_key_learnings(self, interactions: List[InteractionRecord]) -> List[str]:
        """Extract key learnings from interactions."""
        learnings = []
        
        # Service reliability patterns
        service_failures = {}
        service_successes = {}
        
        for interaction in interactions:
            service = interaction.service_used
            if interaction.success:
                service_successes[service] = service_successes.get(service, 0) + 1
            else:
                service_failures[service] = service_failures.get(service, 0) + 1
        
        # Learning about service reliability
        for service in set(list(service_failures.keys()) + list(service_successes.keys())):
            failures = service_failures.get(service, 0)
            successes = service_successes.get(service, 0)
            total = failures + successes
            
            if total >= 3:  # Enough samples
                success_rate = successes / total
                if success_rate < 0.5:
                    learnings.append(f"{service} showing low reliability ({success_rate:.1%} success rate)")
                elif success_rate > 0.9:
                    learnings.append(f"{service} highly reliable for these task types ({success_rate:.1%} success rate)")
        
        # Task complexity patterns
        complexity_outcomes = {}
        for interaction in interactions:
            complexity = interaction.task_analysis.get('complexity', 0.5)
            complexity_bin = int(complexity * 4) / 4  # Round to nearest 0.25
            if complexity_bin not in complexity_outcomes:
                complexity_outcomes[complexity_bin] = {'success': 0, 'total': 0}
            
            complexity_outcomes[complexity_bin]['total'] += 1
            if interaction.success:
                complexity_outcomes[complexity_bin]['success'] += 1
        
        for complexity, outcomes in complexity_outcomes.items():
            if outcomes['total'] >= 2:
                success_rate = outcomes['success'] / outcomes['total']
                if success_rate < 0.5:
                    learnings.append(f"Tasks with complexity {complexity:.2f} often fail ({success_rate:.1%} success)")
        
        # Fallback patterns
        fallback_tasks = [i for i in interactions 
                         if i.execution_result.get('execution_metadata', {}).get('fallback_used')]
        if len(fallback_tasks) > len(interactions) * 0.3:
            learnings.append(f"High fallback usage ({len(fallback_tasks)}/{len(interactions)} tasks)")
        
        return learnings
    
    def _analyze_service_usage(self, interactions: List[InteractionRecord]) -> Dict[str, Any]:
        """Analyze service usage patterns."""
        stats = {
            'service_counts': {},
            'avg_response_times': {},
            'success_rates': {},
            'fallback_frequency': 0
        }
        
        service_times = {}
        service_outcomes = {}
        
        for interaction in interactions:
            service = interaction.service_used
            
            # Count usage
            stats['service_counts'][service] = stats['service_counts'].get(service, 0) + 1
            
            # Response times
            if service not in service_times:
                service_times[service] = []
            service_times[service].append(interaction.execution_time)
            
            # Outcomes
            if service not in service_outcomes:
                service_outcomes[service] = {'success': 0, 'total': 0}
            service_outcomes[service]['total'] += 1
            if interaction.success:
                service_outcomes[service]['success'] += 1
            
            # Fallback tracking
            if interaction.execution_result.get('execution_metadata', {}).get('fallback_used'):
                stats['fallback_frequency'] += 1
        
        # Calculate averages
        for service, times in service_times.items():
            stats['avg_response_times'][service] = sum(times) / len(times)
        
        for service, outcomes in service_outcomes.items():
            stats['success_rates'][service] = outcomes['success'] / outcomes['total']
        
        stats['fallback_frequency'] = stats['fallback_frequency'] / len(interactions)
        
        return stats
    
    async def _write_audit_log(self, record: InteractionRecord):
        """Write to permanent audit log."""
        audit_entry = {
            'interaction_id': record.interaction_id,
            'timestamp': record.timestamp.isoformat(),
            'user_input': record.user_input,
            'task_analysis': record.task_analysis,
            'reasoning_trace': [
                {
                    'step_type': trace.step_type.value,
                    'content': trace.content,
                    'timestamp': trace.timestamp.isoformat(),
                    'metadata': trace.metadata
                }
                for trace in record.reasoning_trace
            ],
            'execution_result': record.execution_result,
            'service_used': record.service_used,
            'execution_time': record.execution_time,
            'success': record.success,
            'importance_score': record.importance_score,
            'tokens_estimate': record.tokens_estimate
        }
        
        # Append to audit log
        with open(self.audit_log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(audit_entry) + '\n')
    
    async def _write_session_log(self, record: InteractionRecord):
        """Write to current session log."""
        session_entry = {
            'interaction_id': record.interaction_id,
            'timestamp': record.timestamp.isoformat(),
            'user_input': record.user_input,
            'service_used': record.service_used,
            'success': record.success,
            'execution_time': record.execution_time
        }
        
        with open(self.session_log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(session_entry) + '\n')
    
    async def _save_compacted_memory(self):
        """Save compacted memory segments."""
        compacted_data = {
            'segments': [asdict(segment) for segment in self.compacted_segments],
            'stats': self.stats,
            'last_updated': datetime.now().isoformat()
        }
        
        # Save with compression
        with gzip.open(f"{self.compacted_memory_path}.gz", 'wt', encoding='utf-8') as f:
            json.dump(compacted_data, f, indent=2)
    
    def _load_compacted_memory(self):
        """Load existing compacted memory."""
        try:
            if Path(f"{self.compacted_memory_path}.gz").exists():
                with gzip.open(f"{self.compacted_memory_path}.gz", 'rt', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Load segments
                for segment_data in data.get('segments', []):
                    segment = CompactedMemory(**segment_data)
                    self.compacted_segments.append(segment)
                
                # Load stats
                self.stats.update(data.get('stats', {}))
                
                logger = logging.getLogger(__name__)
                logger.info(f"📚 Loaded {len(self.compacted_segments)} compacted memory segments")
        
        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Could not load compacted memory: {e}")
    
    def get_context_summary(self) -> str:
        """Get a summary of current context for LLM."""
        summary_parts = []
        
        # Compacted memory summary
        if self.compacted_segments:
            summary_parts.append(f"Previous Sessions ({len(self.compacted_segments)} compacted segments):")
            for segment in self.compacted_segments[-3:]:  # Last 3 segments
                summary_parts.append(f"• {segment.summary}")
        
        # Active memory summary
        if self.active_interactions:
            summary_parts.append(f"\nCurrent Session ({len(self.active_interactions)} active interactions):")
            
            # Recent important interactions
            important_interactions = sorted(
                self.active_interactions, 
                key=lambda x: x.importance_score, 
                reverse=True
            )[:5]
            
            for interaction in important_interactions:
                summary_parts.append(
                    f"• {interaction.user_input[:50]}... "
                    f"({'Success' if interaction.success else 'Failed'}, "
                    f"{interaction.service_used}, "
                    f"importance: {interaction.importance_score:.2f})"
                )
        
        # Key learnings
        all_learnings = []
        for segment in self.compacted_segments:
            all_learnings.extend(segment.key_learnings)
        
        if all_learnings:
            summary_parts.append(f"\nKey Learnings:")
            for learning in all_learnings[-5:]:  # Most recent learnings
                summary_parts.append(f"• {learning}")
        
        return '\n'.join(summary_parts)
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory management statistics."""
        active_tokens = sum(i.tokens_estimate for i in self.active_interactions)
        compacted_tokens = sum(s.compacted_tokens for s in self.compacted_segments)
        
        return {
            'active_interactions': len(self.active_interactions),
            'active_tokens': active_tokens,
            'compacted_segments': len(self.compacted_segments),
            'compacted_tokens': compacted_tokens,
            'total_interactions': self.stats['total_interactions'],
            'total_compactions': self.stats['total_compactions'],
            'compression_ratio': self.stats['compression_ratio'],
            'memory_efficiency': (compacted_tokens / (active_tokens + compacted_tokens)) if (active_tokens + compacted_tokens) > 0 else 0
        }


# Example usage
async def demo_memory_manager():
    """Demonstrate memory management."""
    print("🧠 Memory Manager Demo")
    print("=" * 50)
    
    manager = MemoryManager()
    
    # Simulate some interactions
    for i in range(10):
        await manager.record_interaction(
            interaction_id=f"demo_{i:03d}",
            user_input=f"Demo task {i}: implement feature {i}",
            task_analysis={'complexity': 0.5 + (i % 3) * 0.2, 'urgency': 0.4},
            reasoning_trace=[],
            execution_result={'success': i % 4 != 0, 'execution_metadata': {'service_used': 'claude_code'}}
        )
    
    print("\n📊 Memory Statistics:")
    stats = manager.get_memory_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print("\n📝 Context Summary:")
    print(manager.get_context_summary())


if __name__ == "__main__":
    asyncio.run(demo_memory_manager())