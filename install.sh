mv face_verify.py /etc/security 
mv gdm-password /etc/pam.d/gdm-password
mv pamy.sh /etc/security/pamy.sh
sudo apt-get update && sudo apt-get install -y build-essential python3-dev