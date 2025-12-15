"""
SRT File Handler
Parse and generate SRT subtitle files.
"""
import re
from typing import List, Dict


class SRTHandler:
    """Handles SRT subtitle file parsing and generation."""
    
    @staticmethod
    def parse_srt(srt_content: str) -> List[Dict]:
        """
        Parse SRT content into a list of entries.
        
        Returns:
            List of dicts with 'index', 'start', 'end', 'text' keys
        """
        entries = []
        
        # Split by double newline (entry separator)
        blocks = re.split(r'\n\n+', srt_content.strip())
        
        for block in blocks:
            lines = block.strip().split('\n')
            
            if len(lines) >= 3:
                try:
                    # First line: index
                    index = int(lines[0].strip())
                    
                    # Second line: timestamp
                    timestamp_match = re.match(
                        r'(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})',
                        lines[1].strip()
                    )
                    
                    if timestamp_match:
                        start_time = timestamp_match.group(1)
                        end_time = timestamp_match.group(2)
                        
                        # Remaining lines: text
                        text = '\n'.join(lines[2:])
                        
                        entries.append({
                            'index': index,
                            'start': start_time,
                            'end': end_time,
                            'text': text,
                            'translated_text': ''
                        })
                except (ValueError, IndexError):
                    continue
        
        return entries
    
    @staticmethod
    def entries_to_srt(entries: List[Dict], use_translated: bool = False) -> str:
        """
        Convert entries back to SRT format.
        
        Args:
            entries: List of entry dicts
            use_translated: If True, use 'translated_text' instead of 'text'
        """
        srt_lines = []
        
        for entry in entries:
            index = entry.get('index', 1)
            start = entry.get('start', '00:00:00,000')
            end = entry.get('end', '00:00:00,000')
            
            if use_translated:
                text = entry.get('translated_text', entry.get('text', ''))
            else:
                text = entry.get('text', '')
            
            srt_lines.append(f"{index}")
            srt_lines.append(f"{start} --> {end}")
            srt_lines.append(text)
            srt_lines.append("")  # Empty line between entries
        
        return '\n'.join(srt_lines)
    
    @staticmethod
    def chunks_to_srt(chunks: List[Dict], use_translated: bool = True) -> str:
        """
        Convert translation chunks (with timestamps) to SRT format.
        
        Args:
            chunks: List of chunks with 'timestamp', 'original_text', 'translated_text'
            use_translated: If True, use translated text
        """
        entries = []
        
        for i, chunk in enumerate(chunks, 1):
            timestamp = chunk.get('timestamp', [0, 0])
            start_seconds = timestamp[0] if timestamp[0] else 0
            end_seconds = timestamp[1] if timestamp[1] else start_seconds + 1
            
            # Convert seconds to SRT timestamp format
            start_time = SRTHandler._seconds_to_srt_time(start_seconds)
            end_time = SRTHandler._seconds_to_srt_time(end_seconds)
            
            if use_translated:
                text = chunk.get('translated_text', chunk.get('original_text', ''))
            else:
                text = chunk.get('original_text', '')
            
            if text:
                entries.append({
                    'index': i,
                    'start': start_time,
                    'end': end_time,
                    'text': text
                })
        
        return SRTHandler.entries_to_srt(entries, use_translated=False)
    
    @staticmethod
    def _seconds_to_srt_time(seconds: float) -> str:
        """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    @staticmethod
    def _srt_time_to_seconds(time_str: str) -> float:
        """Convert SRT timestamp to seconds."""
        match = re.match(r'(\d{2}):(\d{2}):(\d{2}),(\d{3})', time_str)
        if match:
            hours = int(match.group(1))
            minutes = int(match.group(2))
            seconds = int(match.group(3))
            millis = int(match.group(4))
            
            return hours * 3600 + minutes * 60 + seconds + millis / 1000
        return 0.0
