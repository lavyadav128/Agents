import argostranslate.package
import argostranslate.translate
from codes import codes

class ArabicEnglishTranslator:
    def __init__(self):
        self.initialized = False
        self._install_packages()
    
    def _install_packages(self):
        """Install translation packages if not already installed"""
        try:
            # Check if English to Arabic package is installed
            from_code = "en"
            to_code = "ar"
            
            # Get installed packages
            installed_packages = argostranslate.package.get_installed_packages()
            available_packages = argostranslate.package.get_available_packages()
            
            # Check if we have the required translation package
            required_package = next(
                (pkg for pkg in available_packages 
                 if pkg.from_code == from_code and pkg.to_code == to_code),
                None
            )
            
            if required_package and not any(
                pkg.from_code == from_code and pkg.to_code == to_code 
                for pkg in installed_packages
            ):
                print("📥 Downloading translation package (English ↔ Arabic)...")
                argostranslate.package.install_from_path(required_package.download())
                print("✅ Translation package installed")
            
            self.initialized = True
        except Exception as e:
            print(f"⚠️ Translation package installation issue: {e}")
            print("📋 Manual installation might be required")
    
    def arabic_to_english(self, text: str) -> str:
        """Translate Arabic query to English for context retrieval"""
        if not self.initialized or not text:
            return text
        
        try:
            # Check if Arabic to English translation is available
            installed_packages = argostranslate.package.get_installed_packages()
            ar_to_en_available = any(
                pkg.from_code == "ar" and pkg.to_code == "en" 
                for pkg in installed_packages
            )
            
            if ar_to_en_available:
                return argostranslate.translate.translate(text, "ar", "en")
            else:
                # Fallback: try English to Arabic in reverse (not ideal but works)
                print("⚠️ Arabic to English translation not available, using fallback")
                return text
        except Exception as e:
            print(f"Translation error (ar->en): {e}")
            return text
    
    def english_to_arabic(self, text: str) -> str:
        """Translate English answer to Arabic for display"""
        if not self.initialized or not text:
            return text
        
        try:
            # Check if English to Arabic translation is available
            installed_packages = argostranslate.package.get_installed_packages()
            en_to_ar_available = any(
                pkg.from_code == "en" and pkg.to_code == "ar" 
                for pkg in installed_packages
            )
            
            if en_to_ar_available:
                return argostranslate.translate.translate(text, "en", "ar")
            else:
                print("⚠️ English to Arabic translation not available")
                return text
        except Exception as e:
            print(f"Translation error (en->ar): {e}")
            return text
    
    def _contains_arabic(self, text: str) -> bool:
        """Check if text contains Arabic characters"""
        arabic_range = range(0x0600, 0x06FF)
        return any(ord(char) in arabic_range for char in text)